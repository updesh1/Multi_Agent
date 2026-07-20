"""Data models shared across the RAG package."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    source: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    source: str
    position: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Chunk":
        return cls(
            id=str(value["id"]),
            source=str(value["source"]),
            position=int(value["position"]),
            text=str(value["text"]),
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    chunk: Chunk
    score: float

    def citation_label(self, number: int) -> str:
        return f"[Source {number}: {self.chunk.source}, chunk {self.chunk.position}]"

