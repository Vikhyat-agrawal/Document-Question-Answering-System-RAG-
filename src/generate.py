from __future__ import annotations

import os
import re
from typing import Any

from retrieve import tokenize


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "for",
    "how",
    "in",
    "is",
    "of",
    "on",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}
DEFINITION_MARKERS = (" is ", " are ", " refers to ", " means ", " is defined as ")


def _clean_sentence(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence).strip()


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = [_clean_sentence(sentence) for sentence in sentences]
    return [sentence for sentence in cleaned if len(sentence.split()) >= 6]


def _source_label(chunk: dict[str, Any], number: int) -> str:
    source = str(chunk.get("source") or "document")
    title = str(chunk.get("title") or "").strip()
    details: list[str] = []

    if chunk.get("page"):
        details.append(f"page {chunk['page']}")
    if chunk.get("section_id") is not None:
        details.append(f"section {chunk['section_id']}")

    suffix = f" ({', '.join(details)})" if details else ""
    if title and title != _pathless_stem(source):
        return f"[{number}] {title} - {source}{suffix}"
    return f"[{number}] {source}{suffix}"


def _pathless_stem(filename: str) -> str:
    return filename.rsplit(".", 1)[0]


def _normalize_context(context: list[str] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, chunk in enumerate(context):
        if isinstance(chunk, dict):
            normalized.append(chunk)
        else:
            normalized.append({"text": chunk, "source": "retrieved context", "score": 0.0})
    return normalized


def _try_local_transformer_answer(query: str, context_text: str) -> str | None:
    model_name = os.getenv("RAG_GENERATION_MODEL")
    if not model_name:
        return None

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True)
        prompt = (
            "Answer the question using only the context.\n\n"
            f"Question: {query}\n\n"
            f"Context: {context_text}\n\n"
            "Answer:"
        )
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        output = model.generate(**encoded, max_new_tokens=180)
        answer = tokenizer.decode(output[0], skip_special_tokens=True).strip()
        return answer or None
    except Exception:
        return None


def _definition_subject(query: str) -> str | None:
    match = re.search(r"\b(?:what|who)\s+(?:is|are|was|were)\s+(.+?)\??$", query.strip(), re.I)
    if not match:
        return None
    subject = re.sub(r"\b(the|a|an)\b", "", match.group(1), flags=re.I)
    return _clean_sentence(subject).lower() or None


def _content_terms(text: str) -> set[str]:
    return {term for term in tokenize(text) if term not in STOPWORDS}


def _sentence_score(query: str, sentence: str, chunk_score: float) -> float:
    query_terms = _content_terms(query)
    sentence_terms = _content_terms(sentence)
    score = (2 * len(query_terms & sentence_terms)) + chunk_score

    subject = _definition_subject(query)
    lowered = f" {sentence.lower()} "
    if subject and subject in lowered:
        score += 4
        subject_pattern = re.escape(subject)
        defines_subject = re.search(
            rf"\b{subject_pattern}\b[\w\s,()/-]{{0,100}}\b(is|are|refers to|means)\b",
            lowered,
        )
        if defines_subject:
            score += 4
    if lowered.strip().startswith(("unlike ", "however ", "although ")):
        score -= 1

    return score


def _extractive_answer(query: str, chunks: list[dict[str, Any]], max_sentences: int = 4) -> str:
    candidates: list[tuple[float, int, str]] = []

    for chunk_number, chunk in enumerate(chunks, start=1):
        chunk_score = float(chunk.get("score") or 0.0)
        sentences = _split_sentences(chunk.get("text", ""))
        if not sentences and chunk.get("text"):
            sentences = [_clean_sentence(chunk["text"])[:500]]

        for sentence in sentences:
            score = _sentence_score(query, sentence, chunk_score)
            candidates.append((score, chunk_number, sentence))

    if not candidates:
        return "I could not find enough relevant context in the indexed documents to answer that."

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    seen_sentences: set[str] = set()

    for _, chunk_number, sentence in candidates:
        lowered = sentence.lower()
        if lowered in seen_sentences:
            continue
        selected.append(f"{sentence} [{chunk_number}]")
        seen_sentences.add(lowered)
        if len(selected) == max_sentences:
            break

    return "Based on the retrieved documents, " + " ".join(selected)


def generate_answer(query: str, context: list[str] | list[dict[str, Any]]) -> str:
    """Generate a grounded answer from retrieved context snippets."""
    chunks = _normalize_context(context)
    if not chunks:
        return "I could not find relevant document context for that question."

    context_text = "\n\n".join(chunk.get("text", "") for chunk in chunks)
    answer = _try_local_transformer_answer(query, context_text)
    if answer is None:
        answer = _extractive_answer(query, chunks)

    source_lines = [_source_label(chunk, number) for number, chunk in enumerate(chunks, start=1)]
    return f"{answer}\n\nSources:\n" + "\n".join(source_lines)
