"""CLI for indexing local docs and querying them."""

import argparse
import sys
from pathlib import Path
from typing import Sequence

from simple_rag.embeddings import build_embedder
from simple_rag.generator import ExtractiveGenerator, GeminiGenerator, OpenAIGenerator
from simple_rag.pipeline import AnswerGenerator, RAGAnswer, RAGPipeline
from simple_rag.store import VectorStore

DEFAULT_INDEX = Path(".rag_index.json")


def _make_generator(backend: str, model: str | None) -> AnswerGenerator:
    if backend == "local":
        return ExtractiveGenerator()
    if backend == "gemini":
        return GeminiGenerator(model=model)
    if backend == "openai":
        return OpenAIGenerator(model=model)
    raise ValueError(f"Unknown backend: {backend}")


def _print_result(result: RAGAnswer, show_sources: bool) -> None:
    print(result.answer)
    if show_sources and result.sources:
        print("\nSources:")
        for i, hit in enumerate(result.sources, start=1):
            snippet = " ".join(hit.chunk.text.split())
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            print(f"  [{i}] {hit.chunk.source}#{hit.chunk.chunk_index} ({hit.score:.3f}): {snippet}")


def _run_ingest(args: argparse.Namespace) -> int:
    embedder = build_embedder(args.embedder, model_name=args.embed_model)
    pipeline = RAGPipeline(store=VectorStore(embedder=embedder))
    count = pipeline.index_path(args.source, chunk_size=args.chunk_size, overlap=args.overlap)
    if count == 0:
        print(f"No .md, .txt, or .pdf documents found in {args.source}", file=sys.stderr)
        return 1
    pipeline.save(args.index)
    print(
        f"Indexed {count} chunks from {args.source} into {args.index} "
        f"(embedder={embedder.kind})"
    )
    return 0


def _run_query(args: argparse.Namespace) -> int:
    gen = _make_generator(args.llm, args.model)
    pipeline = RAGPipeline.load(args.index, generator=gen)
    result = pipeline.ask(args.question, top_k=args.top_k)
    _print_result(result, show_sources=args.show_sources)
    return 0


def _run_chat(args: argparse.Namespace) -> int:
    gen = _make_generator(args.llm, args.model)
    pipeline = RAGPipeline.load(args.index, generator=gen)
    print(f"Loaded {len(pipeline.store)} chunks from {args.index}. Type 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        result = pipeline.ask(question, top_k=args.top_k)
        print()
        _print_result(result, show_sources=args.show_sources)
    return 0


def _add_shared_query_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--index", default=str(DEFAULT_INDEX), help="Index file path")
    sub.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    sub.add_argument("--show-sources", action="store_true", help="Show matched source chunks")
    sub.add_argument(
        "--llm",
        choices=("local", "gemini", "openai"),
        default="local",
        help="Answer backend",
    )
    sub.add_argument("--model", default=None, help="Model name for gemini or openai backend")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(prog="simple-rag", description="Local RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index a file or directory")
    ingest.add_argument("source", help="Document file or folder")
    ingest.add_argument("--index", default=str(DEFAULT_INDEX), help="Output index path")
    ingest.add_argument("--chunk-size", type=int, default=400, help="Characters per chunk")
    ingest.add_argument("--overlap", type=int, default=80, help="Overlap between chunks")
    ingest.add_argument(
        "--embedder",
        choices=("auto", "minilm", "tfidf"),
        default="auto",
        help="Embedding backend (default: auto, uses minilm if installed)",
    )
    ingest.add_argument(
        "--embed-model",
        default=None,
        help="Hugging Face SentenceTransformer model (default: all-MiniLM-L6-v2)",
    )
    ingest.set_defaults(func=_run_ingest)

    query = subparsers.add_parser("query", help="Ask one question")
    query.add_argument("question", help="Question to answer")
    _add_shared_query_args(query)
    query.set_defaults(func=_run_query)

    chat = subparsers.add_parser("chat", help="Interactive Q&A loop")
    _add_shared_query_args(chat)
    chat.set_defaults(func=_run_chat)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
