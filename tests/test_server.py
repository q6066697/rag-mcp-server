"""Unit-тесты MCP tools. Векторный поиск (Qdrant/OpenAI) и cross-encoder
мокаются, чтобы тесты не требовали живого индекса, сети или API-ключа."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from rag_mcp_server import server


@pytest.fixture(autouse=True)
def _seed_doc_registry():
    """Подменяет реестр документов на предсказуемый фикстурный набор,
    не зависящий от содержимого data/."""
    docs = {
        "hybrid-search.md": {
            "doc_id": "hybrid-search.md",
            "title": "Hybrid Search",
            "text": "Hybrid search combines dense and sparse retrieval via RRF. " * 5,
        },
        "reranking.md": {
            "doc_id": "reranking.md",
            "title": "Reranking",
            "text": "Cross-encoder reranking reorders candidates by reading query and passage jointly.",
        },
    }
    with patch.object(server, "_doc_registry", docs):
        yield docs


class TestSearchDocuments:
    def test_returns_ranked_hits_deduped_by_doc(self):
        fake_hits = [
            {"doc_id": "hybrid-search.md", "chunk_index": 0, "text": "hybrid chunk A", "score": 0.9},
            {"doc_id": "hybrid-search.md", "chunk_index": 1, "text": "hybrid chunk B", "score": 0.5},
            {"doc_id": "reranking.md", "chunk_index": 0, "text": "rerank chunk", "score": 0.7},
        ]
        with patch.object(server, "_require_index"), \
             patch.object(server, "hybrid_search", return_value=fake_hits) as mock_search:
            result = server.search_documents("what is hybrid search?", top_k=5)

        mock_search.assert_called_once()
        assert [r["doc_id"] for r in result] == ["hybrid-search.md", "reranking.md"]
        assert result[0]["score"] == 0.9
        assert result[0]["title"] == "Hybrid Search"
        assert "snippet" in result[0]

    def test_top_k_is_clamped_between_1_and_20(self):
        with patch.object(server, "_require_index"), \
             patch.object(server, "hybrid_search", return_value=[]) as mock_search:
            server.search_documents("query", top_k=999)

        called_top_k = mock_search.call_args.kwargs["top_k"]
        assert called_top_k == 20 * 3  # top_k clamped to 20, hybrid_search asked for 3x

    def test_raises_helpful_error_when_index_missing(self):
        mock_index = MagicMock()
        mock_index.collection_exists.return_value = False
        with patch.object(server, "_get_dense_index", return_value=mock_index):
            with pytest.raises(RuntimeError, match="core.indexing"):
                server.search_documents("anything")


class TestGetDocument:
    def test_returns_full_text_for_known_doc(self):
        text = server.get_document("reranking.md")
        assert "Cross-encoder reranking" in text

    def test_returns_helpful_message_for_unknown_doc(self):
        result = server.get_document("does-not-exist.md")
        assert "not found" in result
        assert "hybrid-search.md" in result


class TestRerankResults:
    def test_reranks_known_candidates_and_skips_unknown(self):
        def fake_rerank(query, candidates, top_k=None):
            # reverse order to prove the reranker's ordering is what's returned
            return list(reversed([{**c, "score": i} for i, c in enumerate(candidates)]))

        mock_reranker = MagicMock()
        mock_reranker.rerank.side_effect = fake_rerank
        with patch.object(server, "_get_reranker", return_value=mock_reranker):
            result = server.rerank_results(
                "query", ["hybrid-search.md", "does-not-exist.md", "reranking.md"]
            )

        assert [r["doc_id"] for r in result] == ["reranking.md", "hybrid-search.md"]
        assert all("title" in r and "snippet" in r for r in result)

    def test_empty_doc_ids_returns_empty_list(self):
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = []
        with patch.object(server, "_get_reranker", return_value=mock_reranker):
            assert server.rerank_results("query", []) == []
