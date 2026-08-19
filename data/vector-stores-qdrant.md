# Vector store: Qdrant

Qdrant is a vector database used to store passage embeddings and search them by similarity. A collection is created with VectorParams, which fixes the vector size and the Distance metric, for example Distance.COSINE. The Python client exposes recreate_collection to drop and rebuild a collection, upsert to write points, and query_points to search.

By default the service listens on port 6333 for the REST/HTTP API and port 6334 for gRPC. Each stored point carries a vector plus a payload; keeping the original text and its source in the payload is what lets the system show the passage and cite it later. Setting with_payload=True on a query returns that payload alongside the score.
