"""Конфигурация проекта — загрузка параметров из .env с дефолтными значениями."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Корень проекта — VKR/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Загружаем .env из корня проекта
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(key: str, default: int) -> int:
    """Прочитать переменную окружения как int."""
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    """Прочитать переменную окружения как float."""
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


# ── OpenRouter API ──────────────────────────────────────────────
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# ── LLM ─────────────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "google/gemma-4-31b-it:free")
LLM_TEMPERATURE: float = _env_float("LLM_TEMPERATURE", 0.3)
LLM_MAX_TOKENS: int = _env_int("LLM_MAX_TOKENS", 2048)

# ── Embeddings ──────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

# ── ChromaDB ────────────────────────────────────────────────────
CHROMA_PERSIST_DIR: str = os.getenv(
    "CHROMA_PERSIST_DIR",
    str(PROJECT_ROOT / "data" / "chroma_db"),
)

# ── Chunking ────────────────────────────────────────────────────
CHUNK_SIZE: int = _env_int("CHUNK_SIZE", 400)
CHUNK_OVERLAP: int = _env_int("CHUNK_OVERLAP", 50)

# ── Retrieval ───────────────────────────────────────────────────
TOP_K: int = _env_int("TOP_K", 5)
DENSE_WEIGHT: float = _env_float("DENSE_WEIGHT", 0.6)
BM25_WEIGHT: float = _env_float("BM25_WEIGHT", 0.4)

# ── Пути ────────────────────────────────────────────────────────
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
CORPUS_DIR: Path = PROJECT_ROOT / "data" / "corpus"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
RESULTS_DIR: Path = PROJECT_ROOT / "experiments" / "results"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
