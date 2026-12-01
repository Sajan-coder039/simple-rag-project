import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from simple_rag.cli import main


class CLITests(unittest.TestCase):
    def test_ingest_and_query(self) -> None:
        docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "rag_index.json"

            ingest_out = io.StringIO()
            with redirect_stdout(ingest_out):
                rc_ingest = main(["ingest", str(docs_dir), "--index", str(index_path)])
            self.assertEqual(rc_ingest, 0)
            self.assertTrue(index_path.exists())
            self.assertIn("Indexed", ingest_out.getvalue())

            query_out = io.StringIO()
            with redirect_stdout(query_out):
                rc_query = main(
                    [
                        "query",
                        "how do I undo the last commit?",
                        "--index",
                        str(index_path),
                        "--show-sources",
                    ]
                )
            self.assertEqual(rc_query, 0)
            output = query_out.getvalue()
            self.assertIn("git_cheatsheet.md", output)
            self.assertIn("git reset --soft HEAD~1", output)
            self.assertIn("Sources:", output)


if __name__ == "__main__":
    unittest.main()
