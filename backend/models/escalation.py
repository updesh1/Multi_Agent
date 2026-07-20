"""Human-escalation API schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


EscalationStatus = Literal["open", "in_progress", "resolved", "closed"]


class EscalationResponse(BaseModel):
    id: str
    session_id: str
    reason: str
    status: EscalationStatus
    created_at: str
    updated_at: str


class EscalationStatusUpdate(BaseModel):
    status: EscalationStatus


class EscalationListResponse(BaseModel):
    session_id: str
    escalations: list[EscalationResponse] = Field(default_factory=list)

