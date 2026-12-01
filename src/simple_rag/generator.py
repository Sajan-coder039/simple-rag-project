"""Answer generators: offline extractor, Gemini API, and OpenAI-compatible API."""

import json
import os
import re
import urllib.error
import urllib.request
from typing import Sequence

from simple_rag.embeddings import tokenize
from simple_rag.store import SearchResult

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

GROUNDED_SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "Cite sources like [1] or by filename. "
    "If the answer isn't in the context, say so."
)


def format_context(results: Sequence[SearchResult]) -> str:
    """Render retrieved chunks into a numbered text block."""
    parts = []
    for i, res in enumerate(results, start=1):
        tag = f"{res.chunk.source}#{res.chunk.chunk_index}"
        parts.append(f"[{i}] ({tag}, score={res.score:.3f})\n{res.chunk.text}")
    return "\n\n".join(parts)


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach LLM API: {exc.reason}") from exc


class ExtractiveGenerator:
    """Picks the most relevant sentences from retrieved chunks without calling an LLM."""

    def __init__(self, max_sentences: int = 4) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        self.max_sentences = max_sentences

    def generate(self, question: str, results: Sequence[SearchResult]) -> str:
        """Build a short bulleted answer from matching sentences."""
        if not results:
            return "Couldn't find anything relevant in the indexed docs for that."

        q_terms = set(tokenize(question))
        scored = []
        seen = set()

        for rank, res in enumerate(results):
            cite = f"{res.chunk.source}#{res.chunk.chunk_index}"
            for raw in SENTENCE_SPLIT_RE.split(res.chunk.text):
                line = re.sub(r"^[-*]\s+", "", raw.strip())
                if not line or line.startswith("#"):
                    continue
                key = line.lower()
                if key in seen:
                    continue
                seen.add(key)

                overlap = len(q_terms & set(tokenize(line)))
                # Reward direct term overlap first, then chunk score and rank.
                score = (overlap * 2.0 + res.score) - (rank * 0.01)
                scored.append((score, line, cite))

        if not scored:
            top = results[0]
            return f"{top.chunk.text} [{top.chunk.source}#{top.chunk.chunk_index}]"

        scored.sort(key=lambda item: item[0], reverse=True)
        lines = ["From the docs:"]
        for _, line, cite in scored[: self.max_sentences]:
            lines.append(f"- {line} [{cite}]")
        return "\n".join(lines)


class GeminiGenerator:
    """Calls Google's Gemini generateContent REST endpoint with retrieved context."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.base_url = (
            base_url
            or os.environ.get(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            )
        ).rstrip("/")
        self.timeout = timeout

    def generate(self, question: str, results: Sequence[SearchResult]) -> str:
        """Send retrieved context and question to Gemini."""
        if not results:
            return "Couldn't find anything relevant in the indexed docs for that."
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is not set (or pass --llm local)."
            )

        payload = {
            "system_instruction": {"parts": [{"text": GROUNDED_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": f"Context:\n{format_context(results)}\n\nQuestion: {question}"
                        }
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.2},
        }
        url = f"{self.base_url}/models/{self.model}:generateContent"
        data = _post_json(
            url,
            payload=payload,
            headers={"x-goog-api-key": self.api_key},
            timeout=self.timeout,
        )

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini API returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not text:
            raise RuntimeError("Gemini API returned empty text")
        return text


class OpenAIGenerator:
    """Calls an OpenAI-compatible /chat/completions endpoint with the retrieved context."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout = timeout

    def generate(self, question: str, results: Sequence[SearchResult]) -> str:
        """Send retrieved context and question to the chat completions API."""
        if not results:
            return "Couldn't find anything relevant in the indexed docs for that."
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set (or pass --llm local).")

        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Context:\n{format_context(results)}\n\nQuestion: {question}",
                },
            ],
        }
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM API returned no choices")
        return str(choices[0]["message"]["content"]).strip()
