"""High-level knowledge-base ingestion and retrieval service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .chunking import split_documents
from .embeddings import EmbeddingProvider
from .loaders import load_directory
from .models import SearchResult
from .vector_store import FaissVectorStore


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IndexReport:
    documents: int
    chunks: int
    errors: tuple[str, ...]


class RAGService:
    def __init__(
        self,
        *,
        knowledge_base_directory: Path,
        storage_directory: Path,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 900,
        chunk_overlap: int = 150,
        default_top_k: int = 4,
        minimum_score: float = 0.22,
    ) -> None:
        self.knowledge_base_directory = knowledge_base_directory.resolve()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.default_top_k = default_top_k
        self.minimum_score = minimum_score
        self.embeddings = EmbeddingProvider(embedding_model)
        self.store = FaissVectorStore(storage_directory.resolve())

    @property
    def indexed_chunks(self) -> int:
        return self.store.size

    def load_existing_index(self) -> bool:
        return self.store.load()

    def rebuild_index(self, *, persist: bool = True) -> IndexReport:
        documents, errors = load_directory(self.knowledge_base_directory)
        chunks = split_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if chunks:
            vectors = self.embeddings.encode([chunk.text for chunk in chunks])
            self.store.build(chunks, vectors)
            if persist:
                self.store.save()
        else:
            self.store.index = None
            self.store.chunks = []
        for error in errors:
            logger.warning("Knowledge-base load error: %s", error)
        return IndexReport(
            documents=len(documents),
            chunks=len(chunks),
            errors=tuple(errors),
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        apply_score_threshold: bool = False,
    ) -> list[SearchResult]:
        cleaned_query = " ".join(query.split())
        if not cleaned_query or self.store.size == 0:
            return []
        vector = self.embeddings.encode([cleaned_query])
        results = self.store.search(vector, top_k or self.default_top_k)
        if apply_score_threshold:
            return [result for result in results if result.score >= self.minimum_score]
        return results

    @staticmethod
    def format_context(results: list[SearchResult]) -> str:
        if not results:
            return "No supporting company information was retrieved."
        return "\n\n".join(
            f"{result.citation_label(number)}\n{result.chunk.text}"
            for number, result in enumerate(results, start=1)
        )

    def has_sufficient_evidence(self, results: list[SearchResult]) -> bool:
        return bool(results and results[0].score >= self.minimum_score)

