# Reranking with a cross-encoder

Retrieval returns a shortlist quickly, but its ordering is coarse. A reranker refines that shortlist by scoring each candidate passage against the query with a cross-encoder - a model that reads the question and the passage together in one pass, instead of comparing two independent vectors. This joint reading captures relevance that bi-encoder embeddings miss, at higher compute cost, so it is applied only to a small shortlist.

A common open reranker is BAAI/bge-reranker-base. The typical flow is: retrieve a shortlist of 20, rerank it, and keep the top 5 for the prompt. Reranking usually gives the largest single quality jump in a RAG pipeline after hybrid search.
