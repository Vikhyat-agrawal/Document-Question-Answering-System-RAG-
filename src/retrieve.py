from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


RAG_INDEX_FILENAME = "rag_index.pkl"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]+", text.lower())


def _normalize(vector: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0:
        return {}
    return {term: value / norm for term, value in vector.items()}


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(term, 0.0) for term, value in left.items())


def _as_chunk(chunk: str | dict[str, Any], index: int) -> dict[str, Any]:
    if isinstance(chunk, dict):
        return chunk
    return {"id": f"chunk-{index}", "text": chunk, "source": "memory"}


class TfidfVectorStore:
    """A small local search index built with normalized TF-IDF vectors."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        idf: dict[str, float],
        vectors: list[dict[str, float]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.chunks = chunks
        self.idf = idf
        self.vectors = vectors
        self.metadata = metadata or {}

    @property
    def size(self) -> int:
        return len(self.chunks)

    @classmethod
    def build(cls, chunks: Iterable[str | dict[str, Any]]) -> "TfidfVectorStore":
        # Convert text or chunk dictionaries into a simple list of retrieval-ready chunks.
        normalized_chunks = [_as_chunk(chunk, index) for index, chunk in enumerate(chunks)]
        term_counts = [Counter(tokenize(chunk.get("text", ""))) for chunk in normalized_chunks]

        document_frequency: Counter[str] = Counter()
        for counts in term_counts:
            document_frequency.update(counts.keys())

        total_documents = max(len(normalized_chunks), 1)
        idf = {
            term: math.log((1 + total_documents) / (1 + frequency)) + 1
            for term, frequency in document_frequency.items()
        }

        vectors = [cls._vectorize_counts(counts, idf) for counts in term_counts]
        return cls(normalized_chunks, idf, vectors)

    @staticmethod
    def _vectorize_counts(counts: Counter[str], idf: dict[str, float]) -> dict[str, float]:
        weighted = {
            term: (1 + math.log(count)) * idf[term]
            for term, count in counts.items()
            if term in idf and count > 0
        }
        return _normalize(weighted)

    def vectorize_query(self, query: str) -> dict[str, float]:
        return self._vectorize_counts(Counter(tokenize(query)), self.idf)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []

        query_vector = self.vectorize_query(query)
        if not query_vector:
            return []

        scored_results: list[tuple[float, dict[str, Any]]] = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = _dot(query_vector, vector)
            if score > 0:
                scored_results.append((score, chunk))

        scored_results.sort(key=lambda item: item[0], reverse=True)

        results: list[dict[str, Any]] = []
        for score, chunk in scored_results[:top_k]:
            results.append({**chunk, "score": score})

        return results

    def save(self, output_dir: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        if metadata is not None:
            self.metadata = metadata

        index_path = output_path / RAG_INDEX_FILENAME
        with index_path.open("wb") as file:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "idf": self.idf,
                    "vectors": self.vectors,
                    "metadata": self.metadata,
                },
                file,
            )

        with (output_path / "chunks.pkl").open("wb") as file:
            pickle.dump(self.chunks, file)

        return index_path

    @classmethod
    def load(cls, input_path: str | Path) -> "TfidfVectorStore":
        path = Path(input_path)
        index_path = path / RAG_INDEX_FILENAME if path.is_dir() else path

        with index_path.open("rb") as file:
            payload = pickle.load(file)

        return cls(
            chunks=payload["chunks"],
            idf=payload["idf"],
            vectors=payload["vectors"],
            metadata=payload.get("metadata", {}),
        )


def build_vector_store(
    chunks: Iterable[str | dict[str, Any]],
    output_dir: str | Path = "vector_store",
    metadata: dict[str, Any] | None = None,
) -> TfidfVectorStore:
    store = TfidfVectorStore.build(chunks)
    store.save(output_dir, metadata=metadata)
    return store


def load_vector_store(input_path: str | Path = "vector_store") -> TfidfVectorStore:
    return TfidfVectorStore.load(input_path)


def retrieve_relevant_chunks(
    query: str, chunks_or_store: list[str] | list[dict[str, Any]] | TfidfVectorStore, top_k: int = 3
) -> list[str] | list[dict[str, Any]]:
    """Return the most relevant chunks for a query."""
    if isinstance(chunks_or_store, TfidfVectorStore):
        return chunks_or_store.search(query, top_k=top_k)

    input_was_text = all(isinstance(chunk, str) for chunk in chunks_or_store)
    store = TfidfVectorStore.build(chunks_or_store)
    results = store.search(query, top_k=top_k)

    if input_was_text:
        return [result["text"] for result in results]
    return results
