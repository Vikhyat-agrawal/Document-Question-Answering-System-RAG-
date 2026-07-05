from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate import generate_answer
from ingest import count_supported_files, ingest_documents
from retrieve import RAG_INDEX_FILENAME, TfidfVectorStore, build_vector_store, load_vector_store


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data"
DATA_OPEN_RAGBENCH_ROOT = DEFAULT_DOCUMENTS_DIR / "open_ragbench"
DATA_OPEN_RAGBENCH_CORPUS = DATA_OPEN_RAGBENCH_ROOT / "pdf" / "arxiv" / "corpus"
DATA_OPEN_RAGBENCH_QUERIES = DATA_OPEN_RAGBENCH_ROOT / "pdf" / "arxiv" / "queries.json"
LEGACY_DATASET_CORPUS = PROJECT_ROOT / "dataset" / "open_ragbench" / "pdf" / "arxiv" / "corpus"
DEFAULT_VECTOR_STORE = PROJECT_ROOT / "vector_store"


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _selected_source_path(args: argparse.Namespace) -> Path:
    if args.documents:
        return _resolve_path(args.documents)
    if args.use_dataset and LEGACY_DATASET_CORPUS.exists():
        return LEGACY_DATASET_CORPUS
    if DATA_OPEN_RAGBENCH_CORPUS.exists():
        return DATA_OPEN_RAGBENCH_CORPUS
    return DEFAULT_DOCUMENTS_DIR


def _max_files(args: argparse.Namespace) -> int | None:
    return None if args.max_files <= 0 else args.max_files


def _source_metadata(args: argparse.Namespace, source_path: Path) -> dict[str, str | int | bool]:
    return {
        "source_path": str(source_path.resolve()),
        "use_dataset": args.use_dataset,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "max_files": _max_files(args) or 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask questions over custom documents with a simple local RAG pipeline."
    )
    parser.add_argument(
        "--documents",
        help=(
            "Folder or file to index. Defaults to data/open_ragbench/pdf/arxiv/corpus "
            "when that Open RAGBench dataset is present, otherwise data/."
        ),
    )
    parser.add_argument("--vector-store", default=str(DEFAULT_VECTOR_STORE), help="Folder for saved index files.")
    parser.add_argument("--query", help="Question to answer. If omitted, the app prompts for one.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve.")
    parser.add_argument("--chunk-size", type=int, default=180, help="Chunk size in words.")
    parser.add_argument("--overlap", type=int, default=40, help="Chunk overlap in words.")
    parser.add_argument(
        "--max-files",
        type=int,
        default=25,
        help="Maximum files to index. Use 0 to index every available file.",
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector store.")
    parser.add_argument(
        "--use-dataset",
        action="store_true",
        help="Index the legacy bundled Open RAGBench corpus from dataset/ if present.",
    )
    parser.add_argument(
        "--sample-queries",
        type=int,
        default=0,
        help="Print this many sample questions from data/open_ragbench and exit.",
    )
    parser.add_argument("--interactive", action="store_true", help="Keep asking questions until exit.")
    return parser.parse_args()


def _build_store(args: argparse.Namespace) -> TfidfVectorStore:
    source_path = _selected_source_path(args)

    chunks = ingest_documents(
        source_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        max_files=_max_files(args),
    )

    if not chunks:
        raise SystemExit(
            "No documents were indexed. Put Open RAGBench at "
            "data/open_ragbench/pdf/arxiv/corpus, or pass --documents path/to/your/files."
        )

    vector_store_path = _resolve_path(args.vector_store)
    store = build_vector_store(
        chunks,
        output_dir=vector_store_path,
        metadata=_source_metadata(args, source_path),
    )
    print(f"Indexed {store.size} chunks from {source_path}")
    return store


def _load_or_build_store(args: argparse.Namespace) -> TfidfVectorStore:
    vector_store_path = _resolve_path(args.vector_store)
    index_path = vector_store_path / RAG_INDEX_FILENAME

    if args.rebuild or not index_path.exists():
        return _build_store(args)

    store = load_vector_store(vector_store_path)
    expected_metadata = _source_metadata(args, _selected_source_path(args))
    stored_metadata = store.metadata

    if stored_metadata != expected_metadata:
        print("Saved index was built for different documents/settings. Rebuilding the vector store.")
        return _build_store(args)

    print(f"Loaded {store.size} indexed chunks from {index_path}")
    return store


def _answer_once(store: TfidfVectorStore, query: str, top_k: int) -> None:
    results = store.search(query, top_k=top_k)
    answer = generate_answer(query, results)
    print()
    print(answer)
    print()


def _print_sample_queries(limit: int) -> None:
    if not DATA_OPEN_RAGBENCH_QUERIES.exists():
        raise SystemExit("No Open RAGBench queries.json found in data/open_ragbench/pdf/arxiv/.")

    with DATA_OPEN_RAGBENCH_QUERIES.open("r", encoding="utf-8") as file:
        queries = json.load(file)

    for index, payload in enumerate(queries.values(), start=1):
        if index > limit:
            break
        query = payload.get("query") if isinstance(payload, dict) else None
        if query:
            print(f"{index}. {query}")


def main() -> None:
    args = parse_args()
    if args.sample_queries > 0:
        _print_sample_queries(args.sample_queries)
        return

    source_path = _selected_source_path(args)
    if args.rebuild:
        available_files = count_supported_files(source_path)
        selected_files = available_files if _max_files(args) is None else min(available_files, args.max_files)
        print(f"Indexing source: {source_path}")
        print(f"Files available: {available_files}")
        print(f"Files selected: {selected_files}")

    store = _load_or_build_store(args)

    if args.query:
        _answer_once(store, args.query, args.top_k)
        return

    while True:
        try:
            query = input("Ask a question (or press Enter to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if not query:
            return

        _answer_once(store, query, args.top_k)

        if not args.interactive:
            return


if __name__ == "__main__":
    main()
