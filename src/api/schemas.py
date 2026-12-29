"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from src.agent.schemas import (
    ChatMessage,
    GroundingReport,
    Preferences,
    RankedMatch,
    SchemaReport,
    ToolTrace,
)
from src.retrieval.models import EmbeddingName, Latency, Mode, SearchFilters, StrictModel

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
SessionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class HealthResponse(StrictModel):
    status: Literal["ok"]
    corpus_size: int
    embedding_provider: EmbeddingName
    embedding_requested: EmbeddingName
    embedding_fallback: str | None = Field(description="Why MiniLM was not used, if requested")
    llm_provider: str
    llm_model: str
    active_sessions: int


class SearchRequest(StrictModel):
    query: Text
    top_k: int = Field(default=10, ge=1, le=50)
    mode: Mode = "hybrid"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    bm25_weight: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    dense_weight: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)


class ChatRequest(StrictModel):
    message: Text
    session_id: SessionId | None = Field(
        default=None, description="Omit to start a session. Unknown or expired ids start fresh.")


class ChatLatency(StrictModel):
    search: Latency | None = Field(description="null when the turn ran no search")
    llm_ms: float = Field(ge=0)
    total_ms: float = Field(ge=0)


class ChatResponse(StrictModel):
    session_id: str
    turn: int = Field(ge=1)
    reply: str
    preferences: Preferences
    matches: list[RankedMatch]
    tool_calls: list[ToolTrace]
    schema_report: SchemaReport
    grounding: GroundingReport
    latency: ChatLatency
    llm_provider: str
    llm_model: str


class SessionResponse(StrictModel):
    session_id: str
    created_at: str
    updated_at: str
    turns: int
    preferences: Preferences
    messages: list[ChatMessage]
    last_match_ids: list[str]


class EvalRunRequest(StrictModel):
    limit: int | None = Field(
        default=None, ge=1, le=40, description="Evenly spaced subset; omit for the full set")


class ErrorResponse(StrictModel):
    detail: str
