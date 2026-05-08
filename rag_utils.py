"""Reusable RAG helpers for the Day 22 lab."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DATA_DIR, ROOT_DIR, load_config


def _resolve_env(name_prefix: str, fallback_prefix: str) -> tuple[str, str, str]:
    model = os.getenv(f"{name_prefix}_MODEL") or os.getenv(f"{fallback_prefix}_MODEL") or os.getenv("OPENAI_MODEL")
    base_url = os.getenv(f"{name_prefix}_BASE_URL") or os.getenv(f"{fallback_prefix}_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv(f"{name_prefix}_API_KEY") or os.getenv(f"{fallback_prefix}_API_KEY") or os.getenv("OPENAI_API_KEY")
    return model, base_url, api_key


KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.txt"
FAISS_INDEX_DIR = ROOT_DIR / ".cache" / "faiss_index_grounded_v2"


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    load_config(require_openai=True)
    model, base_url, api_key = _resolve_env("MIMO", "OPENAI")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )


def get_embeddings() -> OpenAIEmbeddings:
    load_config(require_openai=True)
    model, base_url, api_key = _resolve_env("EMBEDDING", "MIMO")
    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base_url or None,
    )


def read_knowledge_base() -> str:
    if not KNOWLEDGE_BASE_PATH.exists():
        raise FileNotFoundError(f"Missing knowledge base: {KNOWLEDGE_BASE_PATH}")
    return KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8", errors="ignore")


def build_vectorstore(
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    force_rebuild: bool = False,
) -> FAISS:
    """Build or load the FAISS index used by all RAG steps."""

    embeddings = get_embeddings()

    if FAISS_INDEX_DIR.exists() and not force_rebuild:
        return FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    text = read_knowledge_base()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(text)
    if not chunks:
        raise RuntimeError("Knowledge base produced zero chunks.")

    vectorstore = FAISS.from_texts(chunks, embeddings)
    FAISS_INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_DIR))
    print(f"Built FAISS index from {len(chunks)} chunks")
    return vectorstore


def format_docs(docs: Iterable) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def retrieve_contexts(retriever, question: str) -> list[str]:
    docs = retriever.invoke(question)
    return [doc.page_content for doc in docs]
