"""Embeddings (TF-IDF sparse and MiniLM dense) and cosine similarity."""

import importlib.util
import math
import re
from collections import Counter
from typing import Sequence

SparseVector = dict[str, float]
DenseVector = list[float]
Vector = SparseVector | DenseVector

DEFAULT_MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOKEN_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)?")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "did", "do", "does", "for", "from", "has", "have", "he", "how",
    "i", "in", "is", "it", "its", "of", "on", "or", "should", "that",
    "the", "there", "these", "they", "this", "those", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you",
})


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase and split text into alphanumeric tokens."""
    tokens = TOKEN_RE.findall(text.lower())
    if not remove_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered or tokens


def _sparse_cosine(a: SparseVector, b: SparseVector) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a

    dot = sum(val * b.get(term, 0.0) for term, val in a.items())
    if dot == 0.0:
        return 0.0

    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _dense_cosine(a: DenseVector, b: DenseVector) -> float:
    if not a or not b:
        return 0.0
    if len(a) != len(b):
        raise ValueError(f"Vector dimensions do not match: {len(a)} != {len(b)}")

    dot = sum(x * y for x, y in zip(a, b))
    if dot == 0.0:
        return 0.0

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Compute cosine similarity between two sparse or two dense vectors."""
    if isinstance(a, dict) and isinstance(b, dict):
        return _sparse_cosine(a, b)
    if isinstance(a, list) and isinstance(b, list):
        return _dense_cosine(a, b)
    raise TypeError("Both vectors must have the same representation (dict or list)")


class TfidfEmbedder:
    """Offline TF-IDF embedder producing L2-normalized sparse vectors."""

    kind = "tfidf"

    def __init__(self, idf: dict[str, float] | None = None) -> None:
        self.idf: dict[str, float] = dict(idf) if idf else {}

    def fit(self, texts: Sequence[str]) -> None:
        """Compute smooth IDF weights across a corpus of texts."""
        n_docs = len(texts)
        if n_docs == 0:
            self.idf = {}
            return

        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))

        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
            for term, count in doc_freq.items()
        }

    def embed(self, text: str) -> SparseVector:
        """Turn a string into an L2-normalized TF-IDF vector."""
        if not self.idf:
            return {}

        tokens = tokenize(text)
        if not tokens:
            return {}

        counts = Counter(tokens)
        weights: SparseVector = {}
        for term, count in counts.items():
            idf = self.idf.get(term)
            if idf is not None:
                weights[term] = (1.0 + math.log(count)) * idf

        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            return {}
        return {term: w / norm for term, w in weights.items()}

    def embed_many(self, texts: Sequence[str]) -> list[SparseVector]:
        """Embed a sequence of texts."""
        return [self.embed(text) for text in texts]


class MiniLMEmbedder:
    """Dense embedder backed by Hugging Face sentence-transformers (all-MiniLM-L6-v2)."""

    kind = "minilm"

    def __init__(self, model_name: str = DEFAULT_MINILM_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for MiniLM embeddings. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                # Download from Hugging Face if not already cached locally.
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: Sequence[str]) -> None:
        """No-op to match the embedder interface; MiniLM uses pretrained weights."""

    def embed(self, text: str) -> DenseVector:
        """Embed a single text into an L2-normalized float vector."""
        return self.embed_many([text])[0]

    def embed_many(self, texts: Sequence[str]) -> list[DenseVector]:
        """Batch-embed texts using the SentenceTransformer model."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]


def is_minilm_available() -> bool:
    """Return True if sentence-transformers is installed in the current Python env."""
    return importlib.util.find_spec("sentence_transformers") is not None


def build_embedder(
    kind: str = "auto",
    model_name: str | None = None,
) -> TfidfEmbedder | MiniLMEmbedder:
    """Create either a MiniLM or TF-IDF embedder."""
    if kind == "auto":
        kind = "minilm" if is_minilm_available() else "tfidf"
    if kind == "minilm":
        return MiniLMEmbedder(model_name=model_name or DEFAULT_MINILM_MODEL)
    if kind == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unsupported embedder: {kind}")
