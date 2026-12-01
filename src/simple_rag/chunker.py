"""Load text, markdown, and PDF files and split them into overlapping chunks."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_EXTENSIONS = (".md", ".txt", ".pdf")


@dataclass(frozen=True)
class Document:
    """Raw document loaded from disk or upload."""

    text: str
    source: str


@dataclass(frozen=True)
class Chunk:
    """Chunk of a document along with its source and character span."""

    text: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int


def extract_pdf_text(source: bytes | Path | str) -> str:
    """Extract text from a PDF path or raw bytes using PyMuPDF."""
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required to read PDF files. Install it with: pip install pymupdf"
        ) from exc

    if isinstance(source, (bytes, bytearray)):
        doc = pymupdf.open(stream=bytes(source), filetype="pdf")
    else:
        doc = pymupdf.open(str(source))

    with doc:
        pages = [page.get_text("text").strip() for page in doc]
    return "\n\n".join(page_text for page_text in pages if page_text)


def load_documents(
    path: Path | str,
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
) -> list[Document]:
    """Read non-empty documents from a file or recursively from a directory."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    allowed = {ext.lower() for ext in extensions}
    if root.is_file():
        files = [root] if root.suffix.lower() in allowed else []
    else:
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed)

    docs = []
    for file_path in files:
        if file_path.suffix.lower() == ".pdf":
            text = extract_pdf_text(file_path).strip()
        else:
            text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        source = file_path.name if root.is_file() else file_path.relative_to(root).as_posix()
        docs.append(Document(text=text, source=source))
    return docs


def _pick_split_point(text: str, start: int, target_end: int) -> int:
    """Try to break on a paragraph, sentence, or word boundary instead of mid-word."""
    if target_end >= len(text):
        return len(text)

    floor = start + max(1, (target_end - start) // 2)
    window = text[floor:target_end]
    for sep in ("\n\n", "\n", ". ", " "):
        pos = window.rfind(sep)
        if pos != -1:
            split_at = floor + pos + (1 if sep == ". " else 0)
            if split_at > start:
                return split_at
    return target_end


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """Split a string into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks = []
    start = 0
    total = len(cleaned)

    while start < total:
        end = _pick_split_point(cleaned, start, min(total, start + chunk_size))
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    text=piece,
                    source=source,
                    chunk_index=len(chunks),
                    start_char=start,
                    end_char=end,
                )
            )
        if end >= total:
            break

        # Always advance at least 1 char and snap to a word start so chunks don't start mid-word.
        next_start = max(start + 1, end - overlap)
        if next_start < total and not cleaned[next_start].isspace():
            while next_start > start + 1 and not cleaned[next_start - 1].isspace():
                next_start -= 1
        while next_start < total and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """Chunk all given documents into one flat list."""
    chunks = []
    for doc in documents:
        chunks.extend(chunk_text(doc.text, doc.source, chunk_size=chunk_size, overlap=overlap))
    return chunks
