# Chunking strategies

Before indexing, long documents are split into smaller passages called chunks. The recursive strategy splits on a hierarchy of separators - paragraphs, then lines, then sentences, then words - so a cut lands on a natural boundary instead of the middle of a word. Fixed-size chunking ignores structure and cuts every N characters; semantic chunking groups sentences by topic similarity.

Two parameters dominate: chunk_size caps how large a chunk can grow, and chunk_overlap copies a tail of the previous chunk into the start of the next so a fact split across a boundary still lands whole in at least one chunk. Typical starting values are a chunk_size around 1000 characters with a chunk_overlap of about 200.
