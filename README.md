# simple-rag

A small RAG (Retrieval-Augmented Generation) tool in Python with both a CLI and a pink-themed Streamlit UI.

It supports:
- **Embeddings**: Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (used automatically when `sentence-transformers` is installed) or a built-in zero-dependency TF-IDF fallback.
- **Answering**: a built-in offline sentence extractor (`local`), Google Gemini (`gemini`), or any OpenAI-compatible API (`openai`).

## Usage

Index the sample docs (or any folder of `.md`, `.txt`, or `.pdf` files):

```bash
PYTHONPATH=src python3 -m simple_rag ingest data/docs
```

To force a specific embedder:

```bash
PYTHONPATH=src python3 -m simple_rag ingest data/docs --embedder minilm
# or offline TF-IDF:
PYTHONPATH=src python3 -m simple_rag ingest data/docs --embedder tfidf
```

Ask a question:

```bash
PYTHONPATH=src python3 -m simple_rag query "why keep chunk overlap at a boundary?" --show-sources
```

Or start an interactive prompt:

```bash
PYTHONPATH=src python3 -m simple_rag chat
```

### Using Gemini or OpenAI (optional)

By default everything runs offline (`--llm local`). If you want Gemini to write natural-language answers from the retrieved chunks, export `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) and pass `--llm gemini`:

```bash
export GOOGLE_API_KEY="your-key-here"
PYTHONPATH=src python3 -m simple_rag query "what is on the release checklist?" --llm gemini
```

For an OpenAI-compatible endpoint:

```bash
export OPENAI_API_KEY="sk-..."
PYTHONPATH=src python3 -m simple_rag query "what is on the release checklist?" --llm openai
```

Optional overrides: `GEMINI_MODEL` (defaults to `gemini-2.5-flash`), `OPENAI_MODEL` (defaults to `gpt-4o-mini`), `OPENAI_BASE_URL`.

## Web UI (Streamlit)

Install the dependencies and run `app.py` (configured with a mint green and teal theme in `.streamlit/config.toml`):

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
