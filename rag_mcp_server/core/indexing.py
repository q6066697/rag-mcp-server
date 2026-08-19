"""Загрузка корпуса, чанкинг и построение dense-индекса в Qdrant.

Портировано из rag-eval-service (app/ingest/{loader,chunking}.py) и
дополнено doc_id/title-схемой, нужной MCP tools (search_documents,
get_document).
"""
from __future__ import annotations

from pathlib import Path

from rag_mcp_server.config import Config
from rag_mcp_server.core.retrieval import DenseIndex

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return fallback


def load_documents(data_dir: Path) -> list[dict]:
    """Читает все .md/.txt из data_dir. Каждый документ:
    {"doc_id": <имя файла>, "title": <заголовок>, "text": <содержимое>}."""
    docs = []
    for path in sorted(Path(data_dir).rglob("*")):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            doc_id = str(path.relative_to(data_dir))
            docs.append({
                "doc_id": doc_id,
                "title": _title_from_markdown(text, fallback=doc_id),
                "text": text,
            })
    return docs


def _split_recursive(text: str, separators: list[str], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    sep, rest = separators[0], separators[1:]
    if sep == "":
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    pieces = []
    for part in text.split(sep):
        part = part.strip()
        if not part:
            continue
        if len(part) <= chunk_size:
            pieces.append(part)
        else:
            pieces.extend(_split_recursive(part, rest, chunk_size))
    return pieces


def _pack_with_overlap(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= chunk_size:
            current = current + " " + piece
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if tail and len(tail) + 1 + len(piece) <= chunk_size:
                current = tail + " " + piece
            else:
                current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Рекурсивный чанкинг по разделителям (абзац -> строка -> предложение
    -> слово -> символ) с перекрытием, чтобы не рвать контекст на границах."""
    pieces = _split_recursive(text, _SEPARATORS, chunk_size)
    return _pack_with_overlap(pieces, chunk_size, chunk_overlap)


def chunk_documents(docs: list[dict], cfg: Config) -> list[dict]:
    """docs -> [{"doc_id", "chunk_index", "text"}, ...]"""
    out = []
    for doc in docs:
        parts = chunk_text(doc["text"], cfg.chunk_size, cfg.chunk_overlap)
        for i, chunk in enumerate(parts):
            out.append({"doc_id": doc["doc_id"], "chunk_index": i, "text": chunk})
    return out


def build_index(cfg: Config) -> tuple[int, int]:
    """Полная переиндексация: читает data_dir, чанкует и (пере)заливает
    dense-индекс в Qdrant. BM25-индекс отдельно строится в памяти при
    старте сервера (build_sparse_index) — это бесплатно и не требует
    переиндексации Qdrant."""
    docs = load_documents(cfg.data_dir)
    if not docs:
        raise RuntimeError(f"No .md/.txt documents found in {cfg.data_dir}")
    chunks = chunk_documents(docs, cfg)

    dense = DenseIndex(cfg)
    dense.recreate_collection()
    n = dense.index_chunks(chunks)
    return len(docs), n


if __name__ == "__main__":
    from rag_mcp_server.config import CONFIG

    n_docs, n_chunks = build_index(CONFIG)
    print(f"Indexed {n_docs} documents -> {n_chunks} chunks into "
          f"Qdrant collection '{CONFIG.collection_name}' "
          f"({'embedded @ ' + str(CONFIG.qdrant_path) if CONFIG.qdrant_mode == 'local' else CONFIG.qdrant_host + ':' + str(CONFIG.qdrant_port)})")
