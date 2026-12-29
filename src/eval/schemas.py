"""Schemas for the frozen query set and evaluation reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from src.retrieval.models import EmbeddingName, Mode, StrictModel

Category = Literal["keyword", "skills", "paraphrase", "synonym", "constraint", "multi_turn"]


class EvalQuery(StrictModel):
    id: str
    category: Category
    turns: list[str] = Field(min_length=1)
    rule: dict[str, Any] = Field(description="Labelling rule, kept for auditing")
    relevant: list[list[str]] = Field(min_length=1, description="Groups of repost ids")


class RankingMetrics(StrictModel):
    recall_at_5: float = Field(ge=0, le=1)
    mrr: float = Field(ge=0, le=1)


class Percentiles(StrictModel):
    p50: float
    p95: float


class LatencySummary(StrictModel):
    bm25_ms: Percentiles
    embed_ms: Percentiles
    faiss_ms: Percentiles
    fusion_ms: Percentiles
    search_total_ms: Percentiles
    agent_turn_ms: Percentiles


class RetrievedJob(StrictModel):
    job_id: str
    title: str
    location: str
    relevant: bool


class FailureCase(StrictModel):
    query_id: str
    category: Category
    query: str
    recall_at_5: float
    reciprocal_rank: float
    relevant_total: int
    top_5: list[RetrievedJob]


class ComplianceFailure(StrictModel):
    query_id: str
    turn: int
    payload: str
    error: str


class EvalReport(StrictModel):
    created_at: str
    embedding_provider: EmbeddingName
    llm_provider: str
    llm_model: str
    corpus_size: int
    queries_evaluated: int
    queries_total: int
    jobs_sha256: str
    queries_sha256: str
    recall_at_5: float = Field(ge=0, le=1, description="Hybrid search on query text, no filters")
    mrr: float = Field(ge=0, le=1, description="Hybrid search, first hit within the top 10")
    schema_compliance_rate: float = Field(
        ge=0, le=1, description="Agent turns whose every raw model payload was valid first time")
    grounding_rate: float = Field(ge=0, le=1, description="Agent turns with no rejected claim")
    by_mode: dict[Mode, RankingMetrics]
    by_category: dict[Category, RankingMetrics]
    agent: RankingMetrics = Field(description="Final-turn matches after preference filters")
    agent_turns: int
    latency: LatencySummary
    failures: list[FailureCase] = Field(description="Hybrid queries with Recall@5 below 1")
    agent_failures: list[FailureCase]
    compliance_failures: list[ComplianceFailure]


class BenchmarkReport(StrictModel):
    created_at: str
    embedding_provider: EmbeddingName
    corpus_size: int
    searches: int
    latency: dict[str, Percentiles]
