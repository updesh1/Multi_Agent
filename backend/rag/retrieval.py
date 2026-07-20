"""Semantic retrieval interface used by the chat service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .embeddings import EmbeddingProvider
from .ingestion import IngestionResult, ingest_knowledge_base
from .models import SearchResult
from .vector_store import FaissVectorStore


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    knowledge_base_directory: Path
    index_directory: Path
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 4
    minimum_score: float = 0.22


class Retriever:
    """Build, persist, load and search the knowledge-base vector index."""

    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self.embedding_provider = EmbeddingProvider(config.embedding_model)
        self.vector_store = FaissVectorStore(config.index_directory.resolve())

    @property
    def indexed_chunks(self) -> int:
        return self.vector_store.size

    def build_index(self, *, persist: bool = True) -> IngestionResult:
        result = ingest_knowledge_base(
            self.config.knowledge_base_directory,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if result.chunks:
            embeddings = self.embedding_provider.encode(
                [chunk.text for chunk in result.chunks]
            )
            self.vector_store.build(list(result.chunks), embeddings)
            if persist:
                self.vector_store.save()
        else:
            self.vector_store.index = None
            self.vector_store.chunks = []
        return result

    def load_index(self) -> bool:
        return self.vector_store.load()

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
    ) -> list[SearchResult]:
        cleaned_query = " ".join(query.split())
        if not cleaned_query or self.vector_store.size == 0:
            return []
        query_embedding = self.embedding_provider.encode([cleaned_query])
        results = self.vector_store.search(
            query_embedding,
            top_k=top_k or self.config.top_k,
        )
        threshold = (
            self.config.minimum_score if minimum_score is None else minimum_score
        )
        return [result for result in results if result.score >= threshold]

    @staticmethod
    def format_context(results: list[SearchResult]) -> str:
        if not results:
            return "No supporting company information was retrieved."
        return "\n\n".join(
            f"{result.citation_label(number)}\n{result.chunk.text}"
            for number, result in enumerate(results, start=1)
        )


__all__ = ["RetrievalConfig", "Retriever", "SearchResult"]

