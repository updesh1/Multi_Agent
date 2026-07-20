"""Deterministic, overlap-aware text chunking."""

from __future__ import annotations

import hashlib
import re

from .models import Chunk, Document


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _stable_chunk_id(source: str, position: int, text: str) -> str:
    value = f"{source}\0{position}\0{text}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:24]


def split_document(
    document: Document,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    text = normalize_text(document.text)
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    position = 0
    while start < len(text):
        proposed_end = min(start + chunk_size, len(text))
        end = proposed_end
        if proposed_end < len(text):
            sentence_boundary = max(
                text.rfind(". ", start, proposed_end),
                text.rfind("? ", start, proposed_end),
                text.rfind("! ", start, proposed_end),
                text.rfind("\n", start, proposed_end),
            )
            word_boundary = text.rfind(" ", start, proposed_end)
            boundary = sentence_boundary if sentence_boundary > start + chunk_size // 2 else word_boundary
            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    id=_stable_chunk_id(document.source, position, chunk_text),
                    source=document.source,
                    position=position,
                    text=chunk_text,
                )
            )
            position += 1

        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            split_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks

