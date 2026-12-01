"""Simple zero-dependency RAG package."""

from simple_rag.chunker import (
    Chunk,
    Document,
    chunk_documents,
    chunk_text,
    extract_pdf_text,
    load_documents,
)
from simple_rag.embeddings import (
    MiniLMEmbedder,
    TfidfEmbedder,
    build_embedder,
    cosine_similarity,
    tokenize,
)
from simple_rag.generator import ExtractiveGenerator, GeminiGenerator, OpenAIGenerator
from simple_rag.pipeline import RAGAnswer, RAGPipeline
from simple_rag.store import SearchResult, VectorStore

__all__ = [
    "Chunk",
    "Document",
    "ExtractiveGenerator",
    "GeminiGenerator",
    "MiniLMEmbedder",
    "OpenAIGenerator",
    "RAGAnswer",
    "RAGPipeline",
    "SearchResult",
    "TfidfEmbedder",
    "VectorStore",
    "build_embedder",
    "chunk_documents",
    "chunk_text",
    "cosine_similarity",
    "extract_pdf_text",
    "load_documents",
    "tokenize",
]
