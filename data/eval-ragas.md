# Answer evaluation with RAGAS

RAGAS is a framework for scoring the generation stage of a RAG system with an LLM acting as judge. Faithfulness checks whether every claim in the answer is supported by the retrieved context, which is the primary signal for hallucination. Answer relevancy checks whether the answer actually addresses the question.

Context precision and context recall evaluate the retrieved passages themselves: precision asks whether the retrieved context is on-topic, recall asks whether the context contained everything needed to answer. Running these metrics on a fixed golden set turns vague quality claims into numbers you can track across changes to chunking, retrieval and prompts.
