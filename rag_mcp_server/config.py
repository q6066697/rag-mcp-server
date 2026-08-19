"""Конфигурация MCP-сервера: параметры со значениями по умолчанию,
переопределяемые переменными окружения / .env. Секреты (API-ключи)
читаются только из окружения, никогда не хардкодятся."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Config:
    # Корпус документов
    data_dir: Path = REPO_ROOT / os.getenv("DATA_DIR", "data")

    # Qdrant: "local" — встроенный режим (файл на диске, без сервера),
    # "server" — подключение к запущенному Qdrant (см. docker-compose.yml)
    qdrant_mode: str = os.getenv("QDRANT_MODE", "local")
    qdrant_path: Path = REPO_ROOT / os.getenv("QDRANT_PATH", "qdrant_data")
    qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port: int = _env_int("QDRANT_PORT", 6333)
    collection_name: str = os.getenv("QDRANT_COLLECTION", "rag_mcp_docs")

    # Эмбеддинги (OpenAI, как в rag-eval-service)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    vector_size: int = _env_int("VECTOR_SIZE", 1536)

    # Реранкер (cross-encoder, локальная модель через sentence-transformers)
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # Параметры чанкинга (портировано из rag-eval-service)
    chunk_size: int = _env_int("CHUNK_SIZE", 1000)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 200)

    # Параметры гибридного поиска
    top_k_dense: int = _env_int("TOP_K_DENSE", 20)
    top_k_sparse: int = _env_int("TOP_K_SPARSE", 20)
    rrf_k: int = _env_int("RRF_K", 60)

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")


CONFIG = Config()
