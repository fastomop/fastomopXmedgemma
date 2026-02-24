"""
Clinical Imaging Pipeline Workflow

4-step workflow: Semantic → Database → Image fetch (from HPC) → Imaging agent.
Fetches images from HPC using local_path from the DB step and passes them to the imaging agent.
"""

import asyncio
import csv
import io
import json
import os
import re
import traceback
from typing import List

from agno.workflow import Workflow, Step
from agno.workflow.types import StepInput, StepOutput
from agno.tools.function import Function

from agno_fastomop.tools.hpc_image import fetch_hpc_image

# Max images to fetch per run (avoid timeouts and token limits)
MAX_IMAGES_TO_FETCH = 5


def parse_local_paths_from_db_content(content: str) -> List[str]:
    """
    Extract local_path values from the database step output.

    Handles CSV-style output (e.g. from OMCP Select_Query), markdown tables,
    and plain text lines that look like absolute paths.

    Returns:
        List of non-empty path strings, deduplicated, up to MAX_IMAGES_TO_FETCH.
    """
    if not content or not content.strip():
        return []

    paths: List[str] = []
    content_stripped = content.strip()

    # 1) Try CSV: header with local_path, then data rows
    if "local_path" in content_stripped.lower():
        try:
            reader = csv.reader(io.StringIO(content_stripped))
            rows = list(reader)
        except Exception:
            rows = []
        if rows:
            header = [c.strip().lower() for c in rows[0]]
            try:
                path_col = header.index("local_path")
            except ValueError:
                path_col = -1
            if path_col >= 0:
                for r in rows[1:]:
                    if path_col < len(r):
                        val = r[path_col].strip()
                        if val and (val.startswith("/") or "." in val):
                            paths.append(val)
        if paths:
            seen = set()
            out = []
            for p in paths:
                if p not in seen and p:
                    seen.add(p)
                    out.append(p)
            return out[:MAX_IMAGES_TO_FETCH]

    # 2) Line-based: lines that look like absolute paths
    for line in content_stripped.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("local_path") or "|" in line and "local_path" in line.lower():
            continue
        # Remove markdown table pipes and split by pipe/table
        if "|" in line:
            parts = [p.strip() for p in line.split("|") if p.strip()]
            for p in parts:
                if p.startswith("/") and ("/" in p[1:] or "." in p):
                    paths.append(p)
                    break
        elif line.startswith("/") and ("/" in line[1:] or "." in line):
            paths.append(line)

    seen = set()
    out = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out[:MAX_IMAGES_TO_FETCH]


def image_fetch_step(step_input: StepInput) -> StepOutput:
    """
    Workflow step: parse previous (Database) step output for local_path,
    fetch those images from HPC, and return them with the DB content for the next step.
    """
    content = step_input.get_last_step_content()
    if isinstance(content, (dict, list)):
        import json
        content = json.dumps(content, default=str)
    text = (content or "").strip()

    paths = parse_local_paths_from_db_content(text)
    images = []
    errors = []
    for remote_path in paths:
        try:
            img = fetch_hpc_image(remote_path=remote_path)
            images.append(img)
        except Exception as e:
            errors.append(f"{remote_path}: {e}")

    # Keep DB content for the imaging agent; optionally append fetch summary
    out_content = text
    if errors:
        out_content = out_content + "\n\n(Image fetch issues: " + "; ".join(errors[:3]) + ")"
    if images:
        out_content = out_content + f"\n\n(Fetched {len(images)} image(s) from HPC for analysis.)"

    return StepOutput(
        content=out_content,
        images=images if images else None,
        success=True,
    )


def make_delegate_to_imaging_with_images_tool(imaging_agent, mcp_tools=None):
    """
    Build a Team tool that deterministically fetches images and delegates to the imaging agent.

    Instead of parsing local_path from the DB agent's prose output (which is error-prone
    due to model hallucination/truncation of hex DICOM IDs), this tool accepts structured IDs
    (subject_id, study_id, image_source_value) and runs a deterministic SQL query to get
    the exact local_path from image_occurrence.

    Args:
        imaging_agent: The Clinical Imaging Agent instance.
        mcp_tools: Shared MCPTools connection for running deterministic SQL queries.
    """

    def _get_schema():
        return os.getenv("CDM_SCHEMA", "omop_gold")

    def _build_image_query(schema, subject_id, study_id=None, image_source_value=None):
        """Build deterministic SQL query for local_path lookup.
        Handles both subject_id and person_id (hashed, >10 digits)."""
        try:
            is_likely_person_id = int(subject_id) > 10_000_000_000
        except (ValueError, TypeError):
            is_likely_person_id = False

        if is_likely_person_id:
            id_condition = f"(io.subject_id = '{subject_id}' OR io.person_id = {subject_id})"
        else:
            id_condition = f"io.subject_id = '{subject_id}'"

        conditions = [id_condition]
        if study_id:
            conditions.append(f"io.study_id = '{study_id}'")
        if image_source_value:
            conditions.append(f"io.image_source_value = '{image_source_value}'")
        where = " AND ".join(conditions)
        return (
            f"SELECT io.local_path, io.image_occurrence_id, io.image_occurrence_date, "
            f"io.image_source_value, io.view_position, io.anatomic_site_source_value, "
            f"io.subject_id, io.person_id "
            f"FROM {schema}.image_occurrence io "
            f"WHERE {where} "
            f"AND io.anatomic_site_source_value ILIKE '%CHEST%' "
            f"LIMIT {MAX_IMAGES_TO_FETCH}"
        )

    async def _run_query_via_mcp(query):
        """Execute a SQL query via the shared MCP connection."""
        if mcp_tools is None:
            raise RuntimeError("No MCP connection available for deterministic image query")
        session = mcp_tools.session
        if session is None:
            raise RuntimeError("MCP session is not initialized")
        result = await session.call_tool("Select_Query", {"query": query})
        # Extract text content from MCP CallToolResult
        if hasattr(result, "content") and result.content:
            if isinstance(result.content, list) and len(result.content) > 0:
                item = result.content[0]
                if hasattr(item, "text"):
                    return item.text
                elif isinstance(item, dict) and "text" in item:
                    return item["text"]
        if isinstance(result, str):
            return result
        return str(result)

    # Capture the main event loop at factory time (when uvicorn is running)
    try:
        _main_loop = asyncio.get_running_loop()
    except RuntimeError:
        _main_loop = None

    def _parse_paths_from_csv(csv_text):
        """Parse local_path from deterministic CSV query result."""
        paths = []
        lines = csv_text.strip().split("\n")
        if len(lines) < 2:
            return paths
        header = [c.strip().lower() for c in lines[0].split(",")]
        if "local_path" not in header:
            return paths
        col_idx = header.index("local_path")
        for line in lines[1:]:
            cols = line.split(",")
            if col_idx < len(cols):
                path = cols[col_idx].strip().strip('"').strip("'")
                if path.startswith("/"):
                    paths.append(path)
        return paths[:MAX_IMAGES_TO_FETCH]

    def delegate_to_imaging_with_images(
        task: str,
        subject_id: str,
        study_id: str = None,
        image_source_value: str = None,
        db_results: str = "",
    ) -> str:
        """Deterministically fetch images by ID lookup, then run imaging agent."""
        print(f"[ImagingDelegation] subject_id={subject_id}, study_id={study_id}, "
              f"image_source_value={image_source_value}")
        print(f"[ImagingDelegation] task={len(task)} chars, db_results={len(db_results or '')} chars")

        # Step 1: Deterministic SQL lookup for local_path
        schema = _get_schema()
        query = _build_image_query(schema, subject_id, study_id, image_source_value)
        print(f"[ImagingDelegation] Deterministic query: {query}")

        paths = []
        try:
            # Run async MCP query from sync context (tool called from agno worker thread)
            import concurrent.futures
            if _main_loop is not None and _main_loop.is_running():
                # Schedule coroutine on the main uvicorn event loop from this worker thread
                future = asyncio.run_coroutine_threadsafe(_run_query_via_mcp(query), _main_loop)
                csv_result = future.result(timeout=120)
            else:
                # No main loop captured — try asyncio.run as last resort
                csv_result = asyncio.run(_run_query_via_mcp(query))

            print(f"[ImagingDelegation] Query result: {csv_result[:500]}")
            paths = _parse_paths_from_csv(csv_result)
        except Exception as e:
            print(f"[ImagingDelegation] Deterministic query failed: {e}")
            traceback.print_exc()

        # Fallback: parse paths from db_results (old behavior)
        if not paths and db_results:
            print("[ImagingDelegation] Falling back to db_results path parsing")
            paths = parse_local_paths_from_db_content(db_results)

        print(f"[ImagingDelegation] Resolved {len(paths)} path(s): {paths[:5]}")

        # Step 2: Fetch images from HPC
        images, errors = [], []
        for p in paths:
            try:
                img = fetch_hpc_image(remote_path=p)
                images.append(img)
                print(f"[ImagingDelegation] Fetched {p} ({len(img.content)} bytes)")
            except Exception as e:
                errors.append(f"{p}: {e}")
                print(f"[ImagingDelegation] Failed {p}: {e}")
                traceback.print_exc()

        # Step 3: Run imaging agent — include db_results as clinical context
        agent_input = task
        if db_results:
            agent_input = f"{task}\n\n--- Clinical Context (from database) ---\n{db_results}"
        print(f"[ImagingDelegation] Running imaging agent with {len(images)} image(s), input={len(agent_input)} chars...")
        try:
            resp = imaging_agent.run(input=agent_input, images=images or None)
            content = (resp.content or "").strip()
            print(f"[ImagingDelegation] Done, {len(content)} chars returned")
        except Exception as e:
            print(f"[ImagingDelegation] Imaging agent error: {e}")
            traceback.print_exc()
            return f"Imaging analysis failed: {e}"

        if errors:
            content += "\n\n(Image fetch errors: " + "; ".join(errors[:3]) + ")"
        return content

    return Function(
        name="delegate_to_imaging_with_images",
        description=(
            "Delegate to the Clinical Imaging Agent with images fetched deterministically. "
            "Use this instead of delegate_task_to_member for the imaging agent. "
            "Pass subject_id (patient ID), and optionally study_id and image_source_value (DICOM ID) "
            "to deterministically look up the exact image path from the database. "
            "Also pass db_results with the Database agent output for clinical context "
            "(CheXpert labels, radiology notes, etc)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Task description for the imaging agent (include the clinical question).",
                },
                "subject_id": {
                    "type": "string",
                    "description": "The subject_id (patient ID) to look up images for.",
                },
                "study_id": {
                    "type": "string",
                    "description": "The study_id to filter to a specific imaging study (optional).",
                },
                "image_source_value": {
                    "type": "string",
                    "description": "The image_source_value / DICOM ID for a specific image (optional).",
                },
                "db_results": {
                    "type": "string",
                    "description": "Full Database agent output for clinical context (CheXpert labels, notes, metadata).",
                },
            },
            "required": ["task", "subject_id"],
        },
        entrypoint=delegate_to_imaging_with_images,
    )


def initialize_clinical_imaging_pipeline(semantic_agent, database_agent, imaging_agent) -> Workflow:
    """
    Build the 4-step Clinical Imaging Pipeline workflow.

    Steps: Semantic → Database → Image fetch (from HPC) → Imaging agent.
    The image-fetch step parses the DB output for local_path and passes fetched
    images to the imaging agent.

    Args:
        semantic_agent: OMOP Semantic Agent (from OMOP workflow).
        database_agent: OMOP Database Agent (from OMOP workflow).
        imaging_agent: Clinical Imaging Agent (from imaging workflow).

    Returns:
        Workflow configured for AgentOS.
    """
    from agno.db.sqlite import SqliteDb

    db = SqliteDb(db_file="db_agent.db")

    return Workflow(
        name="Clinical Imaging Pipeline",
        db=db,
        debug_mode=True,
        steps=[
            Step(
                name="Semantic Extraction",
                agent=semantic_agent,
                description="Extract clinical concepts and classify imaging query",
                add_workflow_history=False,
                num_history_runs=0,
            ),
            Step(
                name="SQL Generation and Execution",
                agent=database_agent,
                description="Query image_occurrence, image_feature, note and get local_path",
                add_workflow_history=False,
                num_history_runs=0,
            ),
            Step(
                name="Image Fetch",
                executor=image_fetch_step,
                description="Fetch images from HPC using local_path from DB results",
            ),
            Step(
                name="Image Analysis",
                agent=imaging_agent,
                description="Analyze fetched images with metadata and reports",
                add_workflow_history=False,
                num_history_runs=0,
            ),
        ],
    )
