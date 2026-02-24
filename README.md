# FastOMOP x MedGemma

Natural language interface for OMOP CDM clinical databases using multi-agent workflows, with integrated medical imaging analysis powered by MedGemma.

## Overview

FastOMOP translates natural language clinical queries into OMOP CDM-compliant SQL queries through multi-agent pipelines. It extends beyond structured data into **clinical imaging**, combining OMOP CDM queries with chest X-ray analysis via Google's MedGemma vision model.

### Core Agents

1. **Semantic Agent**: Maps clinical terms to OMOP concepts and evaluates query intent
2. **Database Agent**: Generates and executes OMOP CDM queries with knowledge-augmented retrieval
3. **Clinical Imaging Agent**: Analyzes chest X-rays using MedGemma (vision-capable model) or synthesizes radiology reports and CheXpert labels when images are unavailable

### Teams

Teams are orchestrated agent groups that coordinate multi-step clinical workflows:

- **OMOP Conversation Team**: Sequential semantic-then-database pipeline for clinical queries with session history
- **OMOP Complex Team**: Same pipeline without history, optimized for one-shot complex queries
- **Clinical Imaging Team**: 3-agent pipeline (semantic → database → imaging) that fetches CXR images from HPC via SSH and passes them to MedGemma for visual analysis
- **Berlin ARDS Classification Team**: 11-step protocol implementing the Berlin Definition of Acute Respiratory Distress Syndrome (see below)

All executions are traced to Langfuse for evaluation and prompt optimization.

## Requirements

- Python 3.13+
- UV package manager
- OMOP CDM database (DuckDB or PostgreSQL via OMCP)
- LLM provider (one of: Azure OpenAI, OpenAI, Anthropic, or Ollama)
- Langfuse account for observability
- **For imaging features**: SSH access to HPC node with DICOM/CXR images, MedGemma model served via Ollama (or use the Google BigQuery version of MIMIC-CXR for testing)

### MedGemma with OMOP Tool Calling

This framework can be used with [medgemma-27b-tools-omop](https://huggingface.co/imageNomop/medgemma-27b-tools-omop), a fine-tuned MedGemma 27B variant with OMOP-aware tool-calling capabilities. The model extends Google's MedGemma with a custom Ollama template that enables structured JSON tool calls for the clinical imaging and ARDS classification pipelines. A custom Agno wrapper (`MedGemmaOllama`) handles extracting tool calls from the model's text output, since Gemma 3 does not have native Ollama tool-calling support.

**Note:** This model is an early-stage fine-tune and requires further reinforcement learning (RL) to improve tool-calling reliability. In its current state, the model may produce malformed JSON, wrap tool calls in markdown, or fail to call tools when expected. The `MedGemmaOllama` wrapper mitigates many of these issues, but production use should include evaluation and monitoring via Langfuse.

## Installation

```bash
# Clone repository
git clone <repository-url>
cd agno_fastomop

# Install dependencies with UV
uv sync

# Set up environment variables
cp .env.example .env
# Edit .env with your credentials
```

## Configuration

### Environment Variables

Create a `.env` file with the following required variables:

```bash
# Langfuse (required)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# OMOP Database (required)
DB_PATH=/path/to/omop.duckdb #or see OMCP docu for set-up of postgresql/ general db set-up
```

**HPC Image Fetching (for imaging teams):**
```bash
HPC_HOST=<your-gpu-node-ip>
HPC_USER=<ssh-username>
HPC_SSH_KEY_PATH=/path/to/.ssh/id_rsa_hpc
HPC_PORT=22
```

Add credentials for your chosen LLM provider:

**Azure OpenAI:**
```bash
AZURE_OPENAI_API_KEY=your_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=your_deployment_name
```

**OpenAI:**
```bash
OPENAI_API_KEY=sk-...
```

**Anthropic:**
```bash
ANTHROPIC_API_KEY=sk-ant-...
```

**Ollama:**
```bash
OLLAMA_HOST=http://localhost:11434
```

### Model Configuration

Edit `config.toml` to configure model providers and agent settings.

**Azure OpenAI:**
```toml
[models]
default_provider = "azure"

[models.providers.azure]
provider = "azure"
model_id = "gpt-4.1"
api_version = "2025-01-01-preview"

[agents.database]
model_provider = "azure"

[agents.semantic]
model_provider = "azure"
```

**OpenAI:**
```toml
[models]
default_provider = "openai"

[models.providers.openai]
provider = "openai"
model_id = "gpt-4-turbo-preview"

[agents.database]
model_provider = "openai"

[agents.semantic]
model_provider = "openai"
```

**Anthropic:**
```toml
[models]
default_provider = "anthropic"

[models.providers.anthropic]
provider = "anthropic"
model_id = "claude-3-5-sonnet-20241022"

[agents.database]
model_provider = "anthropic"

[agents.semantic]
model_provider = "anthropic"
```

**Ollama:**
```toml
[models]
default_provider = "ollama"

[models.providers.ollama]
provider = "ollama"
model_id = "qwen2.5:7b"

[agents.database]
model_provider = "ollama"

[agents.semantic]
model_provider = "ollama"
```

**Mixed Providers (cost optimization):**
```toml
[models]
default_provider = "azure"

[agents.database]
model_provider = "azure"  # Use Azure GPT-4 for complex SQL generation

[agents.semantic]
model_provider = "ollama"  # Use local model for concept mapping
```

### MCP Server Configuration

Configure the OMOP MCP server path in `config.toml`:

```toml
[omcp]
transport = "stdio"
command = "uv run --directory /path/to/omcp_server python src/omcp/main.py"
```

## Bootstrap

Initialize prompts and knowledge base before first use:

```bash
uv run python -m agno_fastomop.bootstrap
```

This uploads agent prompts to Langfuse and builds the OMOP world model knowledge base.

## Usage

### Interactive Mode

```bash
uv run python -m agno_fastomop.run_agent
```

Enter queries at the prompt:

```
Enter your query: Patients taking metformin
Processing...
==================================================
The query found 127 patients taking metformin.
==================================================
```

Type `exit` to quit.

### Batch Processing

Create a JSON file with queries:

```json
[
  "Patients taking amlodipine 2.5 MG Oral Tablet",
  "Distribution of patients by birth year",
  "Patients with diabetes and hypertension within 90 days"
]
```

Run batch processing:

```bash
uv run python -m agno_fastomop.run_agent --batch queries.json
```

Results are saved to `queries_results.json` with the following structure:

```json
{
  "metadata": {
    "total_queries": 10,
    "successful_queries": 9,
    "failed_queries": 1,
    "average_execution_time": 25.3
  },
  "results": [
    {
      "query_id": 1,
      "query": "Patients taking metformin",
      "status": "success",
      "response": "The query found 127 patients taking metformin.",
      "execution_time": 22.1
    }
  ]
}
```

### Supported Input Formats

Batch mode accepts multiple JSON formats:

**Simple list:**
```json
["query 1", "query 2"]
```

**With metadata:**
```json
[
  {
    "query": "Patients with diabetes",
    "category": "condition",
    "expected_count": 100
  }
]
```

**Dictionary format:**
```json
{
  "queries": ["query 1", "query 2"]
}
```

### Web Interface

Launch the web-based interface powered by AgentOS:

```bash
uv run python -m agno_fastomop.web_interface
```

The backend runs at `http://localhost:7777` and exposes the API (workflows, agents). To use the **web UI** (chat, workflow execution, monitoring), you must connect it via the **AgentOS Control Plane**:

1. With the backend running, open [os.agno.com](https://os.agno.com) and sign in
2. Click **"Add new OS"**
3. Add your instance:
   - **Endpoint URL**: `http://localhost:7777` (or `http://<your-ip>:7777` for network access)
   - **OS Name**: e.g. "FastOMOP" or "Development"
4. Use the Control Plane to chat with agents, run workflows, and view traces.

The Control Plane connects directly from your browser to your AgentOS runtime. Auto-reload is disabled on the backend to prevent DuckDB file locking conflicts.

## Architecture

### OMOP Query Pipeline

```
User Query → Semantic Agent → Database Agent → Response
```

1. **Semantic Agent**: Queries OMOP concept table to map terms to standard concepts
2. **Database Agent**: Generates SQL using retrieved concepts and OMOP world model knowledge

### Clinical Imaging Pipeline

```
User Query → Semantic Agent → Database Agent → Image Fetch (HPC/SSH) → MedGemma Analysis
```

1. **Semantic Agent**: Classifies the query and extracts imaging-relevant concepts
2. **Database Agent**: Queries `image_occurrence`, `image_feature` (CheXpert labels), and `note` tables
3. **Image Fetch**: Deterministic SQL lookup for `local_path`, then fetches DICOM/PNG images from HPC via SSH (paramiko)
4. **Clinical Imaging Agent**: MedGemma analyzes the fetched chest X-rays with clinical context from CheXpert labels and radiology notes

The `delegate_to_imaging_with_images` tool handles the image fetch and delegation deterministically — it runs a SQL query against `image_occurrence` to resolve the exact `local_path` by `subject_id`/`study_id`, avoiding reliance on LLM-parsed paths.

### Berlin ARDS Classification

The Berlin ARDS Classification Team implements a structured 11-step protocol for classifying patients according to the [Berlin Definition (2012)](https://doi.org/10.1001/jama.2012.5669) of Acute Respiratory Distress Syndrome.

**All four Berlin criteria must be met:**

| Criterion | Data Source | OMOP Tables |
|-----------|-------------|-------------|
| 1. Timing (onset within 7 days) | Conditions + procedures | `condition_occurrence`, `procedure_occurrence` |
| 2. Chest Imaging (bilateral opacities) | CXR images + CheXpert + radiology notes | `image_occurrence`, `image_feature`, `note` |
| 3. Origin of Edema (non-cardiogenic) | BNP, LVEF, heart failure dx | `measurement`, `condition_occurrence` |
| 4. Oxygenation (PaO2/FiO2 with PEEP >= 5) | Lab measurements | `measurement` |

**Workflow steps:**
1. Patient identification via Semantic Agent
2. Timing data: conditions (respiratory failure, pneumonia, sepsis) and procedures (ventilation, intubation)
3. Oxygenation: PaO2, FiO2, PEEP, SpO2 from LOINC-coded measurements
4. Cardiac assessment: BNP/NT-proBNP, LVEF, heart failure/fluid overload diagnoses
5. Image occurrences: chest X-rays with `local_path` for HPC fetch
6. CheXpert labels + radiology notes
7. **MedGemma CXR analysis (mandatory)**: bilateral opacities, effusion/collapse exclusion, cardiomegaly detection, support devices
8. Deterministic classification via `classify_berlin_ards` tool (rule-based, no LLM inference)
9. Structured report generation

**Key design decisions:**
- MedGemma visual assessment has **highest weight** for the imaging criterion — it overrides CheXpert labels when available
- Classification logic is entirely **deterministic** (rule-based Python, no LLM) — the `classify_berlin_ards` tool evaluates each criterion with explicit thresholds
- MedGemma cardiomegaly detection feeds into **both** the imaging criterion and the cardiac exclusion criterion
- Batch classification is supported via `classify_berlin_ards_batch`

### Observability

All workflow executions are traced to Langfuse via the `@observe()` decorator:

- Full execution traces with timing
- Agent interactions and tool calls
- LLM prompts and completions
- MCP tool execution results

Access traces at your Langfuse dashboard for evaluation and debugging.

### Knowledge Base

The database agent uses a LanceDB vector store containing OMOP CDM documentation:

- Table schemas and relationships
- SQL query patterns for common use cases
- Domain-specific conventions

Located at: `src/agno_fastomop/knowledge/omop_world_model/`

### Prompt Management

Agent prompts are stored in Langfuse and loaded dynamically (with local file fallback):

- `semantic_agent`: Concept mapping and query classification
- `database_agent`: SQL generation guidelines for OMOP CDM
- `imaging_agent`: CXR analysis with MedGemma (direct image + text synthesis modes)
- `ards_classifier`: 11-step Berlin ARDS orchestrator protocol
- `supervisor`: Orchestration logic (alternative pattern)

Prompts can be versioned and A/B tested through Langfuse.

## Development

### Project Structure

```
agno_fastomop/
├── src/agno_fastomop/
│   ├── agents/                    # Agent definitions
│   │   ├── database.py            # OMOP Database Agent
│   │   ├── semantic.py            # OMOP Semantic Agent
│   │   ├── imaging.py             # Clinical Imaging Agent (MedGemma)
│   │   ├── supervisor.py          # Supervisor agent (alternative pattern)
│   │   └── factory.py             # Model factory (Azure, OpenAI, Ollama, etc.)
│   ├── workflows/                 # Workflow orchestration
│   │   ├── omop_workflow.py       # Core OMOP query pipeline
│   │   ├── imaging_workflow.py    # Standalone imaging workflow
│   │   └── clinical_imaging_pipeline.py  # 4-step semantic→DB→fetch→imaging pipeline
│   ├── tools/                     # Custom Function tools
│   │   ├── ards_classifier.py     # Berlin ARDS deterministic classification
│   │   └── hpc_image.py           # SSH-based HPC image fetching (paramiko)
│   ├── models/                    # Custom model wrappers
│   │   └── medgemma_ollama.py     # MedGemma Ollama wrapper with tool-call support
│   ├── schemas/                   # Pydantic models
│   ├── prompts/                   # Local prompt templates (Langfuse fallback)
│   │   ├── semantic_agent_fastomop.txt
│   │   ├── database_agent.txt
│   │   ├── imaging_agent.txt
│   │   └── ards_classifier.txt    # 11-step Berlin ARDS orchestrator prompt
│   ├── knowledge/                 # OMOP world model (LanceDB vector store)
│   ├── observability/             # Langfuse integration
│   └── bootstrap.py               # Initialization script
├── web_interface.py               # AgentOS web server (teams + workflows)
├── config.toml                    # Configuration
└── README.md
```

### Adding New Query Patterns

1. Update OMOP world model in `knowledge/omop_world_model/omop_knowledge.md`
2. Re-run bootstrap to update vector store
3. Test with sample queries
4. Monitor execution in Langfuse

### Updating Prompts

1. Edit local prompt files in `src/agno_fastomop/prompts/`
2. Run bootstrap to upload to Langfuse
3. Agents will use new prompts on next execution

### Testing

```bash
# Run interactive mode with test queries
uv run python -m agno_fastomop.run_agent

# Run batch mode with evaluation dataset
uv run python -m agno_fastomop.run_agent --batch test_queries.json
```

## Validation

Verify configuration:

```bash
uv run python -c "from agno_fastomop.config import validate_config; validate_config(); print('Configuration valid')"
```

## License



## Citation



## Contact

k24118093@kcl.ac.uk
