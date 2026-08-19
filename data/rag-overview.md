# Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) grounds a language model's answers in an external body of documents instead of relying only on parameters memorised during training. The pipeline has two stages: an offline indexing stage that splits documents into passages and stores their embeddings, and an online query stage that retrieves the passages closest to the question and pastes them into the prompt as context.

The quality of a RAG system is decided before the model is ever called. If retrieval returns the wrong passages, even a strong model produces a confident but wrong answer, because it can only reason over the context it is handed. This is why evaluation starts with retrieval quality and only then measures whether the final answer stays faithful to the retrieved context.
