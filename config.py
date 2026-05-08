"""Shared configuration for the Day 22 LangSmith/RAG lab."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
EVIDENCE_DIR = ROOT_DIR / "evidence"


def load_config(require_langsmith: bool = False, require_openai: bool = False) -> dict:
    """Load .env and return sanitized runtime settings."""

    load_dotenv(ROOT_DIR / ".env")

    if os.getenv("LANGSMITH_API_KEY") and not os.getenv("LANGCHAIN_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]

    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    os.environ.setdefault("LANGCHAIN_PROJECT", "2A202600084-HuynhNhutHuy-Day22")
    os.environ.setdefault("OPENAI_BASE_URL", "https://api.openai.com/v1")
    os.environ.setdefault("OPENAI_MODEL", "gpt-5.4-mini")
    os.environ.setdefault("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    os.environ.setdefault("MIMO_BASE_URL", os.environ["OPENAI_BASE_URL"])
    os.environ.setdefault("MIMO_MODEL", os.environ["OPENAI_MODEL"])
    os.environ.setdefault("MIMO_EMBEDDING_MODEL", os.environ["OPENAI_EMBEDDING_MODEL"])

    # Alias for people using non-OpenAI-compatible naming. If set, these are used
    # as fallbacks by rag_utils.
    os.environ.setdefault("LLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    os.environ.setdefault("LLM_BASE_URL", os.environ["OPENAI_BASE_URL"])
    os.environ.setdefault("LLM_MODEL", os.environ["OPENAI_MODEL"])
    os.environ.setdefault("EMBEDDING_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    os.environ.setdefault("EMBEDDING_BASE_URL", os.environ.get("OPENAI_BASE_URL", ""))
    os.environ.setdefault("EMBEDDING_MODEL", os.environ["OPENAI_EMBEDDING_MODEL"])

    missing = []
    if require_langsmith and not os.getenv("LANGCHAIN_API_KEY"):
        missing.append("LANGCHAIN_API_KEY")
    if require_openai and not (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("MIMO_API_KEY")
        or os.getenv("LLM_API_KEY")
    ):
        missing.append("OPENAI_API_KEY or MIMO_API_KEY")
    if missing:
        raise RuntimeError(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + ". Fill them in .env first."
        )

    return {
        "langchain_project": os.getenv("LANGCHAIN_PROJECT", ""),
        "langchain_endpoint": os.getenv("LANGCHAIN_ENDPOINT", ""),
        "openai_base_url": os.getenv("OPENAI_BASE_URL", ""),
        "openai_model": os.getenv("OPENAI_MODEL", ""),
        "openai_embedding_model": os.getenv("OPENAI_EMBEDDING_MODEL", ""),
        "has_langsmith_key": bool(os.getenv("LANGCHAIN_API_KEY")),
        "has_openai_key": bool(os.getenv("OPENAI_API_KEY")),
    }


def main() -> None:
    cfg = load_config()
    print("Config loaded")
    print(f"LangSmith project : {cfg['langchain_project']}")
    print(f"LangSmith endpoint: {cfg['langchain_endpoint']}")
    print(f"OpenAI endpoint   : {cfg['openai_base_url']}")
    print(f"Default LLM model : {cfg['openai_model']}")
    print(f"Embedding model   : {cfg['openai_embedding_model']}")
    print(f"LangSmith key set : {cfg['has_langsmith_key']}")
    print(f"OpenAI key set    : {cfg['has_openai_key']}")


if __name__ == "__main__":
    main()
