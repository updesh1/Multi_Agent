"""Request and response schemas for the chat API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agents.base import AgentName


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, min_length=1, max_length=100)


class SourceResponse(BaseModel):
    document: str
    chunk: int = Field(ge=0)
    score: float
    preview: str


class ChatResponse(BaseModel):
    session_id: str
    message_id: str
    agents: list[AgentName]
    answer: str
    sources: list[SourceResponse] = Field(default_factory=list)
    escalated: bool = False
    escalation_id: str | None = None
    escalation_reason: str | None = None


class ConversationMessage(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    agents: list[str] = Field(default_factory=list)
    sources: list[dict] = Field(default_factory=list)
    escalated: bool = False
    created_at: str


class ConversationResponse(BaseModel):
    session_id: str
    messages: list[ConversationMessage]

