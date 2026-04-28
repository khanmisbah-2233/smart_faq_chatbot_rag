"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppSettings:
    groq_api_key: str | None
    groq_model: str
    embedding_model_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_relevance_score: float
    llm_temperature: float


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _optional_secret_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None

    value = value.strip()
    if not value or value == "your_groq_api_key_here":
        return None

    return value


def load_settings() -> AppSettings:
    """Load application settings with safe defaults for local development."""

    load_dotenv(override=True)

    chunk_size = max(200, _int_env("CHUNK_SIZE", 900))
    chunk_overlap = max(0, _int_env("CHUNK_OVERLAP", 150))

    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 5)

    return AppSettings(
        groq_api_key=_optional_secret_env("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=max(1, _int_env("TOP_K", 4)),
        min_relevance_score=min(max(_float_env("MIN_RELEVANCE_SCORE", 0.35), 0.0), 1.0),
        llm_temperature=min(max(_float_env("LLM_TEMPERATURE", 0.1), 0.0), 2.0),
    )
