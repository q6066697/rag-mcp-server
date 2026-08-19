# Hybrid search

Hybrid search runs a dense (embedding) retriever and a sparse (BM25) retriever over the same corpus and merges their results. The point is coverage: dense catches paraphrased and conceptual questions, sparse catches exact-token questions, and the union surfaces relevant passages that either method alone would rank too low to reach the final context.

A shortlist is taken from each retriever - for example the top 20 from each - and the two ranked lists are fused into one. Fusion must handle the fact that dense scores and BM25 scores live on completely different scales, which is why rank-based fusion is preferred over adding raw scores.
