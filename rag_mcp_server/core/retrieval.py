"""Гибридная retrieval-логика: dense (Qdrant) + sparse (BM25) + RRF-слияние,
плюс опциональный cross-encoder реранкинг.

Портировано из rag-eval-service (app/retrieval/{dense,sparse,hybrid,rerank}.py),
адаптировано под doc_id/title-схему и embedded-режим Qdrant (без внешнего
сервера) для self-contained демо. Оригинал:
https://github.com/{owner}/rag-eval-service
"""
from __future__ import annotations

import re
import uuid

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from rag_mcp_server.config import Config


def embed_texts(texts: list[str], cfg: Config) -> list[list[float]]:
    """Батч-эмбеддинги через OpenAI: список текстов -> список векторов
    в том же порядке."""
    client = OpenAI(api_key=cfg.openai_api_key, timeout=120.0)
    resp = client.embeddings.create(model=cfg.embedding_model, input=texts)
    return [item.embedding for item in resp.data]


class DenseIndex:
    """Плотный (векторный) индекс поверх Qdrant.

    В режиме cfg.qdrant_mode == "local" клиент работает embedded —
    хранит данные в файле на диске (cfg.qdrant_path) без отдельного
    процесса/докера. В режиме "server" подключается к Qdrant,
    поднятому через docker-compose.yml (cfg.qdrant_host/qdrant_port).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.collection = cfg.collection_name
        if cfg.qdrant_mode == "local":
            cfg.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(cfg.qdrant_path))
        else:
            self.client = QdrantClient(host=cfg.qdrant_host, port=cfg.qdrant_port, timeout=120)

    def collection_exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def recreate_collection(self) -> None:
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.cfg.vector_size, distance=Distance.COSINE),
        )

    def index_chunks(self, chunks: list[dict], batch_size: int = 64) -> int:
        """chunks: [{"doc_id", "chunk_index", "text"}, ...]"""
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = embed_texts([c["text"] for c in batch], self.cfg)
            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={
                        "text": c["text"],
                        "doc_id": c["doc_id"],
                        "chunk_index": c["chunk_index"],
                    },
                )
                for c, vec in zip(batch, vectors)
            ]
            self.client.upsert(collection_name=self.collection, points=points)
            total += len(points)
        return total

    def search(self, query: str, top_k: int) -> list[dict]:
        """Эмбеддит запрос тем же эмбеддером и возвращает top_k ближайших
        чанков с payload и score (косинусная близость)."""
        qvec = embed_texts([query], self.cfg)[0]
        hits = self.client.query_points(
            collection_name=self.collection,
            query=qvec,
            limit=top_k,
            with_payload=True,
        ).points
        return [
            {
                "text": h.payload["text"],
                "doc_id": h.payload["doc_id"],
                "chunk_index": h.payload.get("chunk_index"),
                "score": h.score,
            }
            for h in hits
        ]

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class SparseIndex:
    """BM25-индекс поверх тех же чанков — ловит точные токены (термины,
    имена, аббревиатуры), которые dense-эмбеддинг может смазать."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([_tokenize(c["text"]) for c in chunks]) if chunks else None

    def search(self, query: str, top_k: int) -> list[dict]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {
                "text": self.chunks[i]["text"],
                "doc_id": self.chunks[i]["doc_id"],
                "chunk_index": self.chunks[i]["chunk_index"],
                "score": float(scores[i]),
            }
            for i in order
        ]


def _key(r: dict) -> str:
    return f"{r['doc_id']}#{r['chunk_index']}"


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> dict[str, float]:
    """Документ на позиции r (с 1) получает вклад 1/(k+r); суммируем по спискам.
    Смешиваем по позициям, а не по сырым score — разные шкалы (косинус vs BM25)
    не мешают друг другу."""
    fused: dict[str, float] = {}
    for results in result_lists:
        for rank, r in enumerate(results, start=1):
            fused[_key(r)] = fused.get(_key(r), 0.0) + 1.0 / (k + rank)
    return fused


def hybrid_search(
    query: str,
    dense_index: DenseIndex,
    sparse_index: SparseIndex,
    cfg: Config,
    top_k: int = 5,
) -> list[dict]:
    """Гибридный поиск: dense (Qdrant) + sparse (BM25), слитые через RRF."""
    dense_results = dense_index.search(query, cfg.top_k_dense)
    sparse_results = sparse_index.search(query, cfg.top_k_sparse)

    fused = reciprocal_rank_fusion([dense_results, sparse_results], k=cfg.rrf_k)
    by_key = {_key(r): r for r in dense_results + sparse_results}

    order = sorted(fused, key=lambda kk: fused[kk], reverse=True)[:top_k]
    out = []
    for kk in order:
        r = dict(by_key[kk])
        r["score"] = fused[kk]
        out.append(r)
    return out


class CrossEncoderReranker:
    """Cross-encoder реранкер: переупорядочивает шортлист, читая (query,
    passage) вместе одной моделью — точнее, чем bi-encoder, но дороже,
    поэтому применяется только к уже отфильтрованному списку кандидатов.

    Модель грузится лениво (при первом использовании), чтобы sentence-
    transformers/torch не требовались для базовых search/get_document.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[dict], top_k: int | None = None) -> list[dict]:
        """candidates: [{"doc_id", "text", ...}, ...] -> отсортировано по
        cross-encoder score по убыванию."""
        if not candidates:
            return []
        model = self._load()
        scores = model.predict([(query, c["text"]) for c in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda cs: cs[1], reverse=True)
        if top_k is not None:
            ranked = ranked[:top_k]
        out = []
        for c, s in ranked:
            r = dict(c)
            r["score"] = float(s)
            out.append(r)
        return out
