# Sparse retrieval with BM25

BM25 is a keyword ranking function. It scores a passage by how often the query's exact terms appear in it, adjusted for term rarity and passage length. Unlike dense embeddings it has no notion of meaning or paraphrase, so it misses synonyms - but it lands exact matches such as function names, error codes, flags and version numbers that embeddings tend to blur.

In Python the rank-bm25 package provides BM25Okapi. You tokenise every chunk into a list of lowercase terms, build the index over those token lists, and call get_scores on the tokenised query to rank all chunks. Because BM25 and dense search fail on opposite cases, they are natural partners for hybrid retrieval.
