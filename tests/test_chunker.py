import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from simple_rag.chunker import (
    chunk_documents,
    chunk_text,
    extract_pdf_text,
    load_documents,
)


class _FakePdfPage:
    def __init__(self, text: str) -> None:
        self._text = text

    def get_text(self, mode: str = "text") -> str:
        return self._text


class _FakePdfDoc:
    def __init__(self, pages: list[str]) -> None:
        self._pages = [_FakePdfPage(p) for p in pages]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def __iter__(self):
        return iter(self._pages)


class ChunkerTests(unittest.TestCase):
    def test_chunk_text_overlap_and_validation(self) -> None:
        text = " ".join(f"word{i}" for i in range(60))
        chunks = chunk_text(text, source="doc.txt", chunk_size=80, overlap=20)
        self.assertGreater(len(chunks), 2)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.source, "doc.txt")
            self.assertEqual(chunk.chunk_index, idx)
            self.assertLessEqual(len(chunk.text), 80)
            self.assertTrue(chunk.text.startswith("word"))

        with self.assertRaises(ValueError):
            chunk_text("hello", "doc.txt", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_text("hello", "doc.txt", chunk_size=10, overlap=10)

    def test_load_documents_filters_extensions_and_empty_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.md").write_text("# Title\nBody text.", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "b.txt").write_text("Nested note.", encoding="utf-8")
            (root / "empty.txt").write_text("   \n", encoding="utf-8")
            (root / "ignored.json").write_text('{"a": 1}', encoding="utf-8")

            docs = load_documents(root)
            self.assertEqual([doc.source for doc in docs], ["a.md", "nested/b.txt"])
            chunks = chunk_documents(docs, chunk_size=100, overlap=10)
            self.assertEqual(len(chunks), 2)

    def test_extract_pdf_text_and_load_pdf(self) -> None:
        fake_pymupdf = types.SimpleNamespace(
            open=lambda *args, **kwargs: _FakePdfDoc(["Page one text.", "", "Page two text."])
        )
        with patch.dict(sys.modules, {"pymupdf": fake_pymupdf}):
            extracted = extract_pdf_text(b"%PDF-1.4 fake")
            self.assertEqual(extracted, "Page one text.\n\nPage two text.")

            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                (root / "sample.pdf").write_bytes(b"%PDF-1.4 fake")
                docs = load_documents(root)
                self.assertEqual(len(docs), 1)
                self.assertEqual(docs[0].source, "sample.pdf")
                self.assertIn("Page two text.", docs[0].text)


if __name__ == "__main__":
    unittest.main()
