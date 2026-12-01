"""In-memory vector store backed by a JSON file on disk."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from simple_rag.chunker import Chunk
from simple_rag.embeddings import (
    DEFAULT_MINILM_MODEL,
    MiniLMEmbedder,
    TfidfEmbedder,
    Vector,
    cosine_similarity,
)

Embedder = TfidfEmbedder | MiniLMEmbedder


@dataclass(frozen=True)
class SearchResult:
    """Retrieved chunk and its cosine similarity score."""

    chunk: Chunk
    score: float


class VectorStore:
    """Stores chunks and their vectors with JSON save/load support."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder if embedder is not None else TfidfEmbedder()
        self.chunks: list[Chunk] = []
        self.vectors: list[Vector] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Add chunks and compute their embeddings."""
        if not chunks:
            return
        self.chunks.extend(chunks)
        if isinstance(self.embedder, TfidfEmbedder):
            texts = [c.text for c in self.chunks]
            self.embedder.fit(texts)
            self.vectors = list(self.embedder.embed_many(texts))
        else:
            new_vectors = self.embedder.embed_many([c.text for c in chunks])
            self.vectors.extend(new_vectors)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Return the top_k most similar chunks for a query."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks:
            return []

        q_vec = self.embedder.embed(query)
        if not q_vec:
            return []

        hits = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = cosine_similarity(q_vec, vec)
            if score > min_score:
                hits.append(SearchResult(chunk=chunk, score=score))

        hits.sort(key=lambda r: r.score, reverse=True)
        return hits[:top_k]

    def save(self, path: Path | str) -> None:
        """Write chunks, vectors, and embedder config to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(self.embedder, MiniLMEmbedder):
            embedder_meta: dict[str, object] = {
                "type": "minilm",
                "model_name": self.embedder.model_name,
            }
        else:
            embedder_meta = {
                "type": "tfidf",
                "idf": self.embedder.idf,
            }

        data = {
            "embedder": embedder_meta,
            "entries": [
                {"chunk": asdict(chunk), "vector": vec}
                for chunk, vec in zip(self.chunks, self.vectors)
            ],
        }
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "VectorStore":
        """Load a previously saved vector store from JSON."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Index file not found: {source}")

        data = json.loads(source.read_text(encoding="utf-8"))
        embedder_meta = data.get("embedder")
        if isinstance(embedder_meta, dict) and embedder_meta.get("type") == "minilm":
            model_name = str(embedder_meta.get("model_name", DEFAULT_MINILM_MODEL))
            embedder: Embedder = MiniLMEmbedder(model_name=model_name)
        else:
            raw_idf = (
                embedder_meta.get("idf", {})
                if isinstance(embedder_meta, dict)
                else data.get("idf", {})
            )
            embedder = TfidfEmbedder(idf={str(k): float(v) for k, v in raw_idf.items()})

        store = cls(embedder=embedder)
        for entry in data.get("entries", []):
            raw_chunk = entry["chunk"]
            store.chunks.append(
                Chunk(
                    text=str(raw_chunk["text"]),
                    source=str(raw_chunk["source"]),
                    chunk_index=int(raw_chunk["chunk_index"]),
                    start_char=int(raw_chunk["start_char"]),
                    end_char=int(raw_chunk["end_char"]),
                )
            )
            raw_vec = entry["vector"]
            if isinstance(raw_vec, list):
                store.vectors.append([float(v) for v in raw_vec])
            else:
                store.vectors.append({str(k): float(v) for k, v in raw_vec.items()})
        return store
