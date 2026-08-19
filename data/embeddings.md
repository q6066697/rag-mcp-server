# Embeddings

An embedding model turns text into a numeric vector so that passages with similar meaning end up close together. The same model must embed both the documents and the query - otherwise the vectors live in different spaces and their distance is meaningless.

OpenAI's text-embedding-3-small produces vectors of 1536 dimensions, while text-embedding-3-large produces 3072 dimensions. The dimension of the vector store collection must match the dimension of the embedding model exactly, or writes are rejected. Cosine similarity is the usual distance metric for these vectors, and it captures paraphrases well but blurs exact tokens such as identifiers and codes.
