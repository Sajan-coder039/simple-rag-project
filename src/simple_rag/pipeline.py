"""Pipeline tying document loading, chunking, search, and generation together."""

from dataclasses import dataclass
from pathlib import Path

from simple_rag.chunker import DEFAULT_EXTENSIONS, chunk_documents, load_documents
from simple_rag.generator import ExtractiveGenerator, GeminiGenerator, OpenAIGenerator
from simple_rag.store import SearchResult, VectorStore

AnswerGenerator = ExtractiveGenerator | GeminiGenerator | OpenAIGenerator


@dataclass(frozen=True)
class RAGAnswer:
    """Answer text paired with the retrieved source chunks."""

    question: str
    answer: str
    sources: list[SearchResult]


class RAGPipeline:
    """Main entry point for indexing documents and asking questions."""

    def __init__(
        self,
        store: VectorStore | None = None,
        generator: AnswerGenerator | None = None,
    ) -> None:
        self.store = store if store is not None else VectorStore()
        self.generator: AnswerGenerator = (
            generator if generator is not None else ExtractiveGenerator()
        )

    def index_path(
        self,
        path: Path | str,
        chunk_size: int = 400,
        overlap: int = 80,
        extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
    ) -> int:
        """Load, chunk, and index documents from a file or folder."""
        docs = load_documents(path, extensions=extensions)
        chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)
        self.store.add_chunks(chunks)
        return len(chunks)

    def ask(
        self,
        question: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> RAGAnswer:
        """Search the index and generate a grounded answer."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        hits = self.store.search(cleaned, top_k=top_k, min_score=min_score)
        answer = self.generator.generate(cleaned, hits)
        return RAGAnswer(question=cleaned, answer=answer, sources=hits)

    def save(self, path: Path | str) -> None:
        """Save the index to disk."""
        self.store.save(path)

    @classmethod
    def load(
        cls,
        path: Path | str,
        generator: AnswerGenerator | None = None,
    ) -> "RAGPipeline":
        """Load an existing index from disk."""
        return cls(store=VectorStore.load(path), generator=generator)
