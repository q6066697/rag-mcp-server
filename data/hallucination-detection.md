# Hallucination detection

A hallucination is a claim the model states confidently that is not supported by its context or by fact. In a RAG system the practical defence is groundedness: every sentence of the answer should be traceable to a retrieved passage. Faithfulness scoring compares each claim to the context and flags the unsupported ones.

Requiring inline citations makes this checkable - if a sentence cannot point to a source passage, it is treated as unsupported. Grounding answers in retrieved documents reduces made-up facts precisely because the model is steered to summarise provided evidence rather than invent from memory. Answers with no supporting context should abstain rather than guess.
