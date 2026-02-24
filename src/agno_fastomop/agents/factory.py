from agno.models.anthropic import Claude
from agno.models.azure import AzureOpenAI
from agno.models.openai import OpenAIChat
from agno.models.ollama import Ollama
from typing import Dict, Any
import os

def create_model(config: Dict) -> Any:
    """
    Create models as per provider settings
    """

    model_type = config.get("MODEL_TYPE", "anthropic")
    model_id = config.get("MODEL_ID", "claude-3-5-sonnet-20241022")

    if model_type == "anthropic":
        return Claude(id=model_id)
    elif model_type == "azure":
        return AzureOpenAI(id=model_id,
                           api_version=config.get("api_version", "2024-10-21"),
                           azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                           azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
                           temperature=config.get("temperature")
                           )
    elif model_type == "openai":
        return OpenAIChat(id=model_id)
    elif model_type == "ollama":
        host = config.get("host")
        num_ctx = config.get("num_ctx")
        reasoning = config.get("reasoning", True)
        options = {}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if not reasoning:
            options["think"] = False
        return Ollama(id=model_id, host=host, options=options or None)
    elif model_type == "ollama_openai":
        # Use Ollama's OpenAI-compatible endpoint (/v1/chat/completions)
        # via Agno's OpenAIChat. This bypasses Ollama's native Harmony
        # parser which has known tool call parsing bugs with gpt-oss models.
        # See: https://github.com/ollama/ollama/issues/12203
        host = config.get("host", "http://localhost:11434")
        base_url = f"{host.rstrip('/')}/v1"
        return OpenAIChat(
            id=model_id,
            base_url=base_url,
            api_key="ollama",
        )
    elif model_type == "ollama_medgemma_tools":
        from agno_fastomop.models.medgemma_ollama import MedGemmaOllama
        host = config.get("host")
        num_ctx = config.get("num_ctx")
        options = {"num_ctx": num_ctx} if num_ctx else None
        return MedGemmaOllama(id=model_id, host=host, options=options)
    else:
        raise ValueError(f"Unknown model type: {model_type}")