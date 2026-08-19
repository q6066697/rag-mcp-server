"""rag-mcp-server — точка входа.

Оборачивает гибридный retrieval-пайплайн (dense Qdrant + BM25 + RRF,
портировано из rag-eval-service) в MCP-сервер поверх stdio-транспорта,
чтобы им можно было пользоваться из Claude Desktop / Claude Code / любого
MCP-клиента как инструментом.

Запуск: `python -m rag_mcp_server.server` (после `python -m
rag_mcp_server.core.indexing` для построения индекса — см. README).

Без `from __future__ import annotations`: FastMCP строит JSON-схему tools
через `inspect.signature()` без резолва отложенных строковых аннотаций —
с PEP 563 типы вроде `list[dict]` ловят TypeError при регистрации tool.
"""

from mcp.server.fastmcp import FastMCP

from rag_mcp_server.config import CONFIG
from rag_mcp_server.core.indexing import chunk_documents, load_documents
from rag_mcp_server.core.retrieval import (
    CrossEncoderReranker,
    DenseIndex,
    SparseIndex,
    hybrid_search,
)

mcp = FastMCP("rag-mcp-server")

# Корпус и BM25-индекс строятся в памяти при старте — это чтение с диска и
# токенизация, без обращений к OpenAI/Qdrant, поэтому это дёшево и не требует
# отдельного шага индексации. Dense-индекс (Qdrant) должен быть построен
# заранее через `python -m rag_mcp_server.core.indexing` (там же живут
# эмбеддинги, требующие OPENAI_API_KEY и, при первом запуске, сетевых
# вызовов к OpenAI).
_docs = load_documents(CONFIG.data_dir)
_doc_registry = {d["doc_id"]: d for d in _docs}
_chunks = chunk_documents(_docs, CONFIG)
_sparse_index = SparseIndex(_chunks)
_dense_index = DenseIndex(CONFIG)
_reranker = CrossEncoderReranker(CONFIG.reranker_model)


def _snippet(text: str, length: int = 280) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length].rsplit(" ", 1)[0] + "…"


def _require_index() -> None:
    if not _dense_index.collection_exists():
        raise RuntimeError(
            f"Qdrant collection '{CONFIG.collection_name}' not found. "
            "Run `python -m rag_mcp_server.core.indexing` first to build the index."
        )


@mcp.tool()
def search_documents(query: str, top_k: int = 5) -> list[dict]:
    """Гибридный поиск (dense-эмбеддинги + BM25, слитые через Reciprocal
    Rank Fusion) по проиндексированному корпусу markdown-документов о RAG,
    поиске и LLM-инфраструктуре.

    Используй этот инструмент, когда нужно найти релевантные документы или
    факты по теме или вопросу пользователя, прежде чем отвечать — вместо
    того, чтобы полагаться на собственные знания. Одинаково хорошо работает
    и для семантических запросов на естественном языке ("как оценивать
    качество ретривера"), и для точных терминов/аббревиатур ("RRF", "BM25"),
    поскольку сочетает векторный и лексический поиск.

    Args:
        query: Запрос на естественном языке или ключевые слова.
        top_k: Сколько документов вернуть (по умолчанию 5, максимум 20).

    Returns:
        Список словарей, отсортированный по убыванию релевантности —
        [{"doc_id": str, "title": str, "snippet": str, "score": float}, ...].
        doc_id — идентификатор документа, который нужно передать в
        get_document(), чтобы получить его полный текст, или в
        rerank_results(), чтобы уточнить порядок кандидатов.
    """
    top_k = max(1, min(top_k, 20))
    _require_index()

    chunk_hits = hybrid_search(query, _dense_index, _sparse_index, CONFIG, top_k=top_k * 3)

    best_per_doc: dict[str, dict] = {}
    for hit in chunk_hits:
        doc_id = hit["doc_id"]
        if doc_id not in best_per_doc or hit["score"] > best_per_doc[doc_id]["score"]:
            best_per_doc[doc_id] = hit

    ranked = sorted(best_per_doc.values(), key=lambda h: h["score"], reverse=True)[:top_k]
    return [
        {
            "doc_id": hit["doc_id"],
            "title": _doc_registry.get(hit["doc_id"], {}).get("title", hit["doc_id"]),
            "snippet": _snippet(hit["text"]),
            "score": round(hit["score"], 4),
        }
        for hit in ranked
    ]


@mcp.tool()
def get_document(doc_id: str) -> str:
    """Возвращает полный текст документа из корпуса по его doc_id.

    Используй этот инструмент после search_documents(), когда сниппета
    недостаточно и нужен полный текст найденного документа — например,
    чтобы процитировать точную формулировку или прочитать раздел, который
    не попал в сниппет.

    Args:
        doc_id: Идентификатор документа, как он возвращается в поле
            "doc_id" у search_documents() (совпадает с именем файла в
            корпусе, например "hybrid-search.md").

    Returns:
        Полный текст документа (markdown). Если doc_id не найден в
        корпусе, вместо ошибки возвращается строка со списком доступных
        doc_id, чтобы клиент мог сразу повторить вызов с корректным
        значением.
    """
    doc = _doc_registry.get(doc_id)
    if doc is None:
        available = ", ".join(sorted(_doc_registry))
        return f"Document '{doc_id}' not found. Available doc_ids: {available}"
    return doc["text"]


@mcp.tool()
def rerank_results(query: str, doc_ids: list[str]) -> list[dict]:
    """Переранжирует переданный список документов-кандидатов относительно
    query с помощью cross-encoder модели, которая читает пару (query,
    документ) вместе — точнее, чем независимое векторное сходство, но
    дороже по compute, поэтому применяется к уже отфильтрованному
    шортлисту, а не ко всему корпусу.

    Используй этот инструмент, когда уже есть список кандидатов (например,
    из search_documents() или собранный вручную из нескольких запросов) и
    нужно уточнить их порядок релевантности перед тем, как процитировать
    top-N пользователю. Для поиска по всему корпусу используй
    search_documents() — этот инструмент только переупорядочивает уже
    известные doc_id и не находит новые документы.

    Args:
        query: Запрос, относительно которого переранжируются документы.
        doc_ids: Список doc_id кандидатов (см. search_documents/
            get_document). Неизвестные doc_id молча пропускаются.

    Returns:
        Список [{"doc_id": str, "title": str, "snippet": str,
        "score": float}, ...], отсортированный по убыванию cross-encoder
        score. score здесь — необязательно вероятность и несравним по
        шкале со score из search_documents() (RRF-скор).
    """
    candidates = [
        {"doc_id": doc_id, "text": _doc_registry[doc_id]["text"][:2000]}
        for doc_id in doc_ids
        if doc_id in _doc_registry
    ]

    ranked = _reranker.rerank(query, candidates)
    return [
        {
            "doc_id": r["doc_id"],
            "title": _doc_registry.get(r["doc_id"], {}).get("title", r["doc_id"]),
            "snippet": _snippet(r["text"]),
            "score": round(r["score"], 4),
        }
        for r in ranked
    ]


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
