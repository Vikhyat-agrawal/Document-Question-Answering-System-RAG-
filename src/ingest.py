from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".json"}
OPEN_RAGBENCH_METADATA_FILES = {"answers.json", "pdf_urls.json", "qrels.json", "queries.json"}
NOISY_SECTION_PREFIXES = (
    "# references",
    "## references",
    "references",
    "# supplementary material",
    "## supplementary material",
    "supplementary material",
)


def clean_text(text: str) -> str:
    """Clean extra whitespace without changing the meaning of the text."""
    return re.sub(r"\s+", " ", text).strip()


def _iter_supported_files(input_path: Path, max_files: int | None = None) -> list[Path]:
    if not input_path.exists():
        return []

    if input_path.is_file():
        files = [input_path] if _is_supported_document_file(input_path) else []
    else:
        # Keep only supported document files and skip hidden folders like .git.
        files = [
            path
            for path in sorted(input_path.rglob("*"))
            if path.is_file() and _is_supported_document_file(path)
        ]

    return files[:max_files] if max_files is not None else files


def _is_supported_document_file(path: Path) -> bool:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False
    if path.name in OPEN_RAGBENCH_METADATA_FILES:
        return False
    if any(part.startswith(".") for part in path.parts):
        return False
    if any(part == "__pycache__" for part in path.parts):
        return False
    return True


def _read_text_file(path: Path) -> list[dict[str, Any]]:
    text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    if not text:
        return []

    return [
        {
            "text": text,
            "source": path.name,
            "path": str(path),
            "title": path.stem,
        }
    ]


def _read_pdf_file(path: Path) -> list[dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF support requires pypdf. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    documents: list[dict[str, Any]] = []
    reader = PdfReader(str(path))

    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if not text:
            continue

        documents.append(
            {
                "text": text,
                "source": path.name,
                "path": str(path),
                "title": path.stem,
                "page": page_number,
            }
        )

    return documents


def _json_text_records(payload: Any, path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    if isinstance(payload, dict) and isinstance(payload.get("sections"), list):
        title = str(payload.get("title") or path.stem)
        document_id = payload.get("id") or path.stem
        authors = payload.get("authors") or []
        categories = payload.get("categories") or []

        for section in payload["sections"]:
            if not isinstance(section, dict):
                continue
            text = clean_text(str(section.get("text") or ""))
            if not text or _is_noisy_section(text):
                continue

            records.append(
                {
                    "text": text,
                    "source": path.name,
                    "path": str(path),
                    "title": title,
                    "document_id": document_id,
                    "authors": authors,
                    "categories": categories,
                    "section_id": section.get("section_id"),
                }
            )

        return records

    if isinstance(payload, dict):
        for field in ("text", "content", "body", "abstract"):
            text = clean_text(str(payload.get(field) or ""))
            if text:
                records.append(
                    {
                        "text": text,
                        "source": path.name,
                        "path": str(path),
                        "title": str(payload.get("title") or path.stem),
                        "document_id": payload.get("id") or path.stem,
                    }
                )
                break
        return records

    if isinstance(payload, list):
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                continue
            for field in ("text", "content", "body", "abstract"):
                text = clean_text(str(item.get(field) or ""))
                if text:
                    records.append(
                        {
                            "text": text,
                            "source": path.name,
                            "path": str(path),
                            "title": str(item.get("title") or path.stem),
                            "document_id": item.get("id") or f"{path.stem}-{index}",
                        }
                    )
                    break

    return records


def _is_noisy_section(text: str) -> bool:
    lowered = text.lstrip().lower()
    return lowered.startswith(NOISY_SECTION_PREFIXES)


def _read_json_file(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return _json_text_records(payload, path)


def load_documents(input_path: str | Path, max_files: int | None = None) -> list[dict[str, Any]]:
    """Load supported documents into text records with source metadata."""
    path = Path(input_path)
    documents: list[dict[str, Any]] = []

    for file_path in _iter_supported_files(path, max_files=max_files):
        suffix = file_path.suffix.lower()

        if suffix in {".txt", ".md"}:
            documents.extend(_read_text_file(file_path))
        elif suffix == ".pdf":
            documents.extend(_read_pdf_file(file_path))
        elif suffix == ".json":
            documents.extend(_read_json_file(file_path))

    return documents


def count_supported_files(input_path: str | Path) -> int:
    """Count indexable files without loading their contents."""
    return len(_iter_supported_files(Path(input_path)))


def chunk_text(text: str, chunk_size: int = 180, overlap: int = 40) -> list[str]:
    """Split text into overlapping word chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += step

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]], chunk_size: int = 180, overlap: int = 40
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []

    for document_index, document in enumerate(documents):
        text_chunks = chunk_text(document["text"], chunk_size=chunk_size, overlap=overlap)

        for chunk_index, text in enumerate(text_chunks):
            metadata = {key: value for key, value in document.items() if key != "text"}
            chunks.append(
                {
                    **metadata,
                    "id": f"chunk-{len(chunks)}",
                    "document_index": document_index,
                    "chunk_index": chunk_index,
                    "text": text,
                }
            )

    return chunks


def ingest_documents(
    input_path: str | Path,
    chunk_size: int = 180,
    overlap: int = 40,
    max_files: int | None = None,
) -> list[dict[str, Any]]:
    """Load documents and return retrieval-ready chunks."""
    documents = load_documents(input_path, max_files=max_files)
    return chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
