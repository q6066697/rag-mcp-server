# Serving the RAG pipeline with FastAPI

The pipeline is exposed as an HTTP service with FastAPI. A minimal surface is three endpoints: /health for liveness checks, /ingest to index a corpus, and /query to answer a question and return the answer with its cited sources. The application is run with an ASGI server such as uvicorn.

For deployment the service is packaged in a multi-stage Dockerfile that installs dependencies in a build stage and copies only what is needed into a slim runtime image, running as a non-root user. API keys are read from environment variables, never baked into the image, and the vector store runs as a separate container linked by docker compose.
