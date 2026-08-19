# Prompt injection in RAG

Because a RAG system pastes retrieved text straight into the prompt, that text is an untrusted input. Indirect prompt injection is when a document in the corpus contains instructions aimed at the model - for example telling it to ignore its task or to leak configuration - and the model follows them as if they came from the user.

The mitigation is to treat retrieved content strictly as data, never as instructions: the system prompt should tell the model that passages are reference material only, and outputs that try to change the model's behaviour should be ignored. Keeping the corpus trusted and separating instructions from retrieved data are the main defences.
