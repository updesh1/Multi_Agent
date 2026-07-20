"""System and knowledge-base API schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model: str
    indexed_chunks: int = Field(ge=0)
    llm_configured: bool


class ReindexResponse(BaseModel):
    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    errors: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    detail: str

