# Notes on how this RAG index works

Instead of pulling in numpy, faiss, or an embedding model just to search a folder of notes, this project uses plain TF-IDF vectors stored in a JSON file (`.rag_index.json` by default).

## Chunking

Documents are split into ~400 character chunks with 80 characters of overlap. Keeping some overlap stops a sentence or fact that lands right on a boundary from getting cut in half across two separate chunks. When possible, splits snap back to a newline or space instead of chopping a word.

## Retrieval and answering

At query time, the question gets vectorized with the same IDF weights and ranked against every chunk by cosine similarity. In local mode, we pull the highest-scoring sentences from the top matches and cite the file name and chunk number.
