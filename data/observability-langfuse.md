# Observability with Langfuse

Langfuse traces an LLM application so you can see what actually happened inside a request. Each run becomes a trace, and every step - retrieval, reranking, the model call - becomes a nested span. For each span you get the input, the output, the token counts, the estimated cost and the latency, which makes it possible to find the slow or expensive step instead of guessing.

Langfuse Cloud offers an EU region for data residency. In a RAG service the natural use is to attach a trace to every query, record which passages were retrieved and their scores, and push evaluation metrics onto the same trace so quality and performance sit in one view.
