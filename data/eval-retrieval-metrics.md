# Retrieval evaluation metrics

Retrieval is evaluated against a golden set of questions, each labelled with the documents that actually contain the answer. Hit rate at k (hit@k) measures the fraction of questions for which at least one relevant document appears in the top k results. Recall at k measures how many of the relevant documents were retrieved.

Mean Reciprocal Rank (MRR) rewards ranking the first relevant document high: for each question it takes 1 divided by the rank of the first relevant hit, then averages across questions. These metrics are computed before any generation, because a retriever that scores poorly here caps the quality of every answer downstream.
