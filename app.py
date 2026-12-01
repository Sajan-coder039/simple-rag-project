"""Streamlit frontend for simple-rag with a mint green and teal blue theme."""

import html
import sys
from pathlib import Path

import streamlit as st

# Allow running `streamlit run app.py` directly without installing the package first.
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from simple_rag.chunker import (
    Document,
    chunk_documents,
    extract_pdf_text,
    load_documents,
)
from simple_rag.embeddings import build_embedder, is_minilm_available
from simple_rag.generator import ExtractiveGenerator, GeminiGenerator, OpenAIGenerator
from simple_rag.pipeline import AnswerGenerator, RAGPipeline
from simple_rag.store import VectorStore

THEME_CSS = """
<style>
.stApp {
    background-color: #eefaf6;
    color: #0c2d2a;
}
[data-testid="stHeader"] {
    background-color: rgba(238, 250, 246, 0.92);
}
[data-testid="stSidebar"] {
    background-color: #d8f3eb;
    border-right: 1px solid #9dd9cb;
    color: #0c2d2a;
}
/* Ensure every heading, label, caption, and radio option stays dark and readable. */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp p,
.stApp span,
.stApp label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label,
[data-testid="stRadio"] div,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span {
    color: #0c2d2a;
}
[data-testid="stCaptionContainer"] p {
    color: #1d524c;
}
[data-testid="stTextInput"] input,
[data-baseweb="input"] input,
[data-baseweb="base-input"] {
    background-color: #ffffff !important;
    color: #0c2d2a !important;
    border-color: #80cbc4 !important;
}
[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff;
    border: 1.5px dashed #4db6ac;
    color: #0c2d2a;
}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {
    color: #1d524c;
}
[data-testid="stFileUploaderDropzone"] button {
    background-color: #e0f5ef;
    color: #005b4f;
    border: 1px solid #00796b;
}
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stFileUploaderDropzone"] button:hover span {
    background-color: #00796b;
    color: #ffffff;
}
[data-testid="stFileUploaderFileName"],
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"],
[data-testid="stThumbValue"] {
    color: #0c2d2a;
}
.stButton > button {
    background-color: #00796b;
    color: #ffffff !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
.stButton > button p,
.stButton > button span {
    color: #ffffff !important;
}
.stButton > button:hover {
    background-color: #005b4f;
    color: #ffffff !important;
}
[data-testid="stBottomBlockContainer"] {
    background-color: #eefaf6;
}
[data-testid="stChatInput"] {
    background-color: #ffffff;
    border: 1px solid #80cbc4;
    border-radius: 12px;
}
[data-testid="stChatInput"] textarea {
    color: #0c2d2a !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #4f7c75 !important;
}
.stChatMessage {
    background-color: #ffffff;
    border: 1px solid #a7e3d6;
    border-radius: 12px;
    padding: 0.6rem 0.85rem;
    color: #0c2d2a;
}
[data-testid="stExpander"] {
    background-color: #f4fcf9;
    border: 1px solid #a7e3d6;
    border-radius: 8px;
}
.source-card {
    background-color: #e3f6f0;
    border-left: 4px solid #00897b;
    color: #0c2d2a;
    padding: 0.6rem 0.8rem;
    border-radius: 6px;
    margin-bottom: 0.5rem;
    font-size: 0.9rem;
}
</style>
"""


def _make_generator(backend: str, api_key: str, model: str) -> AnswerGenerator:
    if backend == "gemini":
        return GeminiGenerator(api_key=api_key or None, model=model or None)
    if backend == "openai":
        return OpenAIGenerator(api_key=api_key or None, model=model or None)
    return ExtractiveGenerator()


def build_pipeline(
    docs_dir: str,
    uploaded_files: list,
    chunk_size: int,
    overlap: int,
    embedder_kind: str,
    backend: str,
    api_key: str,
    model: str,
) -> tuple[RAGPipeline, int, list[str]]:
    """Index local folder docs plus any uploaded files into a fresh pipeline."""
    docs: list[Document] = []
    skipped: list[str] = []
    folder = Path(docs_dir.strip()) if docs_dir.strip() else None
    if folder and folder.exists():
        docs.extend(load_documents(folder))

    for uploaded in uploaded_files:
        raw_bytes = uploaded.getvalue()
        if uploaded.name.lower().endswith(".pdf"):
            text = extract_pdf_text(raw_bytes).strip()
        else:
            text = raw_bytes.decode("utf-8", errors="replace").strip()
        if text:
            docs.append(Document(text=text, source=uploaded.name))
        else:
            skipped.append(uploaded.name)

    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)
    store = VectorStore(embedder=build_embedder(embedder_kind))
    store.add_chunks(chunks)

    generator = _make_generator(backend, api_key, model)
    return RAGPipeline(store=store, generator=generator), len(docs), skipped


def render_sources(sources: list) -> None:
    """Show retrieved chunks inside a collapsible expander."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for hit in sources:
            src = html.escape(hit.chunk.source)
            snippet = html.escape(hit.chunk.text)
            st.markdown(
                f'<div class="source-card">'
                f"<strong>{src}#{hit.chunk.chunk_index}</strong> "
                f"(score: {hit.score:.3f})<br>{snippet}"
                f"</div>",
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(page_title="Simple RAG", page_icon="🍃", layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)

    st.title("Simple RAG")
    st.caption("Document search and Q&A powered by MiniLM embeddings & optional Gemini")

    with st.sidebar:
        st.header("Documents & Index")
        docs_dir = st.text_input("Docs folder", value="data/docs")
        uploaded_files = st.file_uploader(
            "Add .md, .txt, or .pdf files",
            type=["md", "txt", "pdf"],
            accept_multiple_files=True,
        )
        default_embed_idx = 0 if is_minilm_available() else 1
        embedder_kind = st.radio(
            "Embeddings",
            options=["minilm", "tfidf"],
            index=default_embed_idx,
            horizontal=True,
            help="minilm uses sentence-transformers/all-MiniLM-L6-v2; tfidf works offline with zero deps.",
        )
        chunk_size = st.slider("Chunk size", min_value=150, max_value=1000, value=400, step=50)
        max_overlap = max(0, chunk_size - 50)
        overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=max_overlap,
            value=min(80, max_overlap),
            step=20,
        )

        st.divider()
        st.header("Answering")
        top_k = st.slider("Top-k chunks", min_value=1, max_value=8, value=3)
        backend = st.radio("Backend", options=["local", "gemini", "openai"], horizontal=True)
        api_key = ""
        model = ""
        if backend == "gemini":
            api_key = st.text_input(
                "Gemini / Google API key",
                type="password",
                placeholder="Uses GEMINI_API_KEY or GOOGLE_API_KEY if blank",
            )
            model = st.text_input("Model", value="gemini-2.5-flash")
        elif backend == "openai":
            api_key = st.text_input(
                "OpenAI API key",
                type="password",
                placeholder="Uses OPENAI_API_KEY if blank",
            )
            model = st.text_input("Model", value="gpt-4o-mini")

        rebuild = st.button("Index documents", use_container_width=True)

    uploaded_sig = tuple(
        (getattr(f, "file_id", f.name), f.name, f.size) for f in (uploaded_files or [])
    )
    needs_rebuild = (
        "pipeline" not in st.session_state
        or rebuild
        or st.session_state.get("embedder_kind") != embedder_kind
        or st.session_state.get("uploaded_sig") != uploaded_sig
    )
    if needs_rebuild:
        try:
            with st.spinner(f"Indexing with {embedder_kind}..."):
                pipeline, doc_count, skipped_uploads = build_pipeline(
                    docs_dir=docs_dir,
                    uploaded_files=uploaded_files or [],
                    chunk_size=chunk_size,
                    overlap=overlap,
                    embedder_kind=embedder_kind,
                    backend=backend,
                    api_key=api_key,
                    model=model,
                )
        except Exception as exc:
            st.error(f"Failed to build index: {exc}")
            return
        st.session_state.pipeline = pipeline
        st.session_state.doc_count = doc_count
        st.session_state.embedder_kind = embedder_kind
        st.session_state.uploaded_sig = uploaded_sig
        st.session_state.skipped_uploads = skipped_uploads
        if rebuild:
            st.toast(f"Indexed {len(pipeline.store)} chunks from {doc_count} docs ({embedder_kind})")
    else:
        # Keep generator settings in sync when switching LLM backend without re-indexing.
        pipeline = st.session_state.pipeline
        pipeline.generator = _make_generator(backend, api_key, model)

    pipeline = st.session_state.pipeline
    for skipped_name in st.session_state.get("skipped_uploads", []):
        st.sidebar.warning(f"No extractable text found in {skipped_name}.")
    st.sidebar.caption(
        f"Indexed {len(pipeline.store)} chunks from {st.session_state.doc_count} docs "
        f"({st.session_state.embedder_kind})."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources", []))

    question = st.chat_input("Ask a question about your docs...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                result = pipeline.ask(question, top_k=top_k)
                st.markdown(result.answer)
                render_sources(result.sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer, "sources": result.sources}
                )
            except Exception as exc:
                err_msg = f"Error: {exc}"
                st.error(err_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err_msg, "sources": []}
                )


if __name__ == "__main__":
    main()
