"""Knowledge-base document ingestion pipeline.

This module discovers PDF, TXT and Markdown files, extracts their text and
converts the documents into chunks ready for embedding.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import split_documents
from .loaders import discover_files, load_directory, load_document
from .models import Chunk, Document


@dataclass(frozen=True, slots=True)
class IngestionResult:
    documents: tuple[Document, ...]
    chunks: tuple[Chunk, ...]
    errors: tuple[str, ...]

    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def ingest_knowledge_base(
    directory: str | Path,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> IngestionResult:
    """Read and chunk every supported document below ``directory``.

    Individual unreadable files are reported in ``errors`` without stopping
    ingestion of the remaining knowledge base.
    """
    knowledge_base_directory = Path(directory).resolve()
    documents, errors = load_directory(knowledge_base_directory)
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return IngestionResult(
        documents=tuple(documents),
        chunks=tuple(chunks),
        errors=tuple(errors),
    )


__all__ = [
    "IngestionResult",
    "discover_files",
    "ingest_knowledge_base",
    "load_document",
]

