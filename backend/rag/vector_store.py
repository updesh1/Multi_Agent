"""Persistent FAISS vector store with JSON chunk metadata."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from .models import Chunk, SearchResult


class VectorStoreError(RuntimeError):
    pass


class FaissVectorStore:
    def __init__(self, storage_directory: Path) -> None:
        self.storage_directory = storage_directory
        self.index_path = storage_directory / "knowledge.index"
        self.metadata_path = storage_directory / "chunks.json"
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self.chunks)

    def build(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk and embedding counts do not match")
        if not chunks:
            self.index = None
            self.chunks = []
            return
        if embeddings.ndim != 2 or embeddings.shape[1] == 0:
            raise VectorStoreError("Embeddings must be a non-empty 2D array")

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks = list(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        if self.index is None or not self.chunks or top_k <= 0:
            return []
        vector = np.asarray(query_embedding, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)
        if vector.ndim != 2 or vector.shape[0] != 1:
            raise VectorStoreError("Query embedding must contain exactly one vector")
        if vector.shape[1] != self.index.d:
            raise VectorStoreError("Query embedding dimension does not match the index")

        scores, indices = self.index.search(
            np.ascontiguousarray(vector), min(top_k, len(self.chunks))
        )
        return [
            SearchResult(chunk=self.chunks[int(index)], score=float(score))
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]

    def save(self) -> None:
        if self.index is None:
            raise VectorStoreError("Cannot save an empty vector index")
        self.storage_directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        payload = {
            "version": 1,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        self.metadata_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self) -> bool:
        if not self.index_path.exists() or not self.metadata_path.exists():
            return False
        try:
            payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            chunks = [Chunk.from_dict(item) for item in payload["chunks"]]
            index = faiss.read_index(str(self.index_path))
        except Exception as exc:
            raise VectorStoreError(f"Could not load persisted vector store: {exc}") from exc
        if index.ntotal != len(chunks):
            raise VectorStoreError("Persisted index and chunk metadata counts differ")
        self.index = index
        self.chunks = chunks
        return True

