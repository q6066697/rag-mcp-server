# Reciprocal Rank Fusion

Reciprocal Rank Fusion (RRF) merges several ranked lists without needing their scores to be comparable. Each list contributes to a document based on its position, not its raw score: a document at rank r receives a contribution of 1 / (k + r). The contributions from every list are summed per document, and the documents are re-sorted by that fused total.

The constant k is a smoothing term that dampens the influence of the very top ranks; a value of k = 60 is a common default. Because RRF mixes by position, a dense cosine score near 0.5 and a BM25 score near 8 can be combined safely - their scales never touch.
