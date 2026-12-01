import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simple_rag import GeminiGenerator, MiniLMEmbedder, RAGPipeline, SearchResult, VectorStore
from simple_rag.chunker import Chunk
from simple_rag.embeddings import cosine_similarity


class _FakeSentenceTransformer:
    def encode(self, texts, normalize_embeddings=True):
        out = []
        for text in texts:
            lower = text.lower()
            vec = [
                1.0 if "overlap" in lower or "chunk" in lower else 0.0,
                1.0 if "git" in lower or "rebase" in lower else 0.0,
                0.1,
            ]
            out.append(vec)
        return out


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class PipelineTests(unittest.TestCase):
    def test_retrieval_and_local_answer(self) -> None:
        pipeline = RAGPipeline()
        docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
        count = pipeline.index_path(docs_dir)
        self.assertGreater(count, 0)

        result = pipeline.ask("why keep chunk overlap at a boundary?", top_k=2)
        self.assertTrue(result.sources)
        self.assertEqual(result.sources[0].chunk.source, "architecture.md")
        self.assertIn("overlap", result.answer.lower())
        self.assertIn("architecture.md#", result.answer)

    def test_no_match_message(self) -> None:
        store = VectorStore()
        store.add_chunks(
            [
                Chunk(
                    text="Use git rebase --abort to restore the branch.",
                    source="git.md",
                    chunk_index=0,
                    start_char=0,
                    end_char=45,
                )
            ]
        )
        pipeline = RAGPipeline(store=store)
        result = pipeline.ask("sourdough starter temperature", top_k=2)
        self.assertEqual(result.sources, [])
        self.assertIn("couldn't find", result.answer.lower())

    def test_save_and_load_roundtrip(self) -> None:
        docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "index.json"
            pipeline = RAGPipeline()
            pipeline.index_path(docs_dir)
            pipeline.save(index_path)

            loaded = RAGPipeline.load(index_path)
            self.assertEqual(len(loaded.store), len(pipeline.store))
            result = loaded.ask("what is on the release checklist?", top_k=3)
            self.assertTrue(any(r.chunk.source == "release_checklist.txt" for r in result.sources))

    def test_dense_minilm_store_roundtrip(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        embedder = MiniLMEmbedder()
        embedder._model = _FakeSentenceTransformer()

        store = VectorStore(embedder=embedder)
        pipeline = RAGPipeline(store=store)
        self.assertIs(pipeline.store, store)
        self.assertIs(pipeline.store.embedder, embedder)
        store.add_chunks(
            [
                Chunk("Chunk overlap prevents lost context.", "arch.md", 0, 0, 36),
                Chunk("Run git rebase --abort to cancel.", "git.md", 0, 0, 34),
            ]
        )
        hits = store.search("chunk overlap", top_k=1)
        self.assertEqual(hits[0].chunk.source, "arch.md")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "minilm.json"
            store.save(path)
            loaded = VectorStore.load(path)
            self.assertIsInstance(loaded.embedder, MiniLMEmbedder)
            loaded.embedder._model = _FakeSentenceTransformer()
            loaded_hits = loaded.search("git rebase", top_k=1)
            self.assertEqual(loaded_hits[0].chunk.source, "git.md")

    def test_gemini_generator_request(self) -> None:
        sample_hits = [SearchResult(Chunk("hello", "a.md", 0, 0, 5), 0.8)]
        with patch.dict("os.environ", {}, clear=True):
            gen_missing = GeminiGenerator()
            with self.assertRaises(RuntimeError):
                gen_missing.generate("test?", sample_hits)

        gen = GeminiGenerator(api_key="test-key", model="gemini-2.5-flash")
        fake_resp = _FakeHTTPResponse(
            {"candidates": [{"content": {"parts": [{"text": "Answer [1]."}]}}]}
        )
        with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
            ans = gen.generate("what?", sample_hits)
            self.assertEqual(ans, "Answer [1].")
            req = mock_open.call_args.args[0]
            self.assertEqual(req.get_header("X-goog-api-key"), "test-key")
            self.assertIn("gemini-2.5-flash:generateContent", req.full_url)


if __name__ == "__main__":
    unittest.main()
