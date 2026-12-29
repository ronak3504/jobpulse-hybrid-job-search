"""Strict Pydantic v2 models for postings, filters and search results."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

EmbeddingName = Literal["minilm", "local-hash"]
Mode = Literal["hybrid", "bm25", "dense"]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class StrictModel(BaseModel):
    """No type coercion and no unknown fields."""

    model_config = ConfigDict(strict=True, extra="forbid")


class JobPosting(StrictModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    location: str = Field(min_length=1)
    remote: bool
    salary_min: int = Field(ge=0, description="Annual, USD")
    salary_max: int = Field(ge=0, description="Annual, USD")
    skills: list[str]
    description: str
    posted_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")

    @model_validator(mode="after")
    def _salary_band(self) -> JobPosting:
        if self.salary_max < self.salary_min:
            raise ValueError("salary_max must be >= salary_min")
        return self

    def search_text(self) -> str:
        """Text that both indexes see. Salary is structured-only, so it is left out."""
        remote = "Remote" if self.remote else "On-site"
        return (
            f"{self.title}. {self.title} at {self.company}. {self.location}. {remote}. "
            f"Skills: {', '.join(self.skills)}. {self.description}"
        )


class SearchFilters(StrictModel):
    locations: list[ShortText] = Field(
        default_factory=list, max_length=20, description="City or country; matches any"
    )
    remote: bool | None = None
    min_salary: int | None = Field(
        default=None, ge=0, le=10_000_000,
        description="Annual USD. Keeps postings whose band reaches this figure.",
    )
    skills: list[ShortText] = Field(
        default_factory=list, max_length=20, description="Must have all"
    )

    @property
    def active(self) -> bool:
        return bool(
            self.locations or self.skills or self.remote is not None or self.min_salary is not None
        )


class StageScore(StrictModel):
    rank: int = Field(ge=1)
    score: float


class JobHit(StrictModel):
    rank: int = Field(ge=1)
    job: JobPosting
    rrf_score: float
    bm25: StageScore | None = Field(description="null when outside the BM25 candidate pool")
    dense: StageScore | None = Field(description="null when outside the FAISS candidate pool")
    duplicate_ids: list[str] = Field(description="Reposts collapsed into this hit")


class Latency(StrictModel):
    filter_ms: float = Field(ge=0)
    bm25_ms: float = Field(ge=0)
    embed_ms: float = Field(ge=0, description="Query embedding")
    faiss_ms: float = Field(ge=0)
    fusion_ms: float = Field(ge=0, description="RRF plus deduplication")
    total_ms: float = Field(ge=0)


class SearchResult(StrictModel):
    query: str
    mode: Mode
    hits: list[JobHit]
    eligible_jobs: int = Field(ge=0, description="Postings left after metadata filters")
    corpus_size: int = Field(ge=0)
    duplicates_collapsed: int = Field(ge=0)
    embedding_provider: EmbeddingName
    latency: Latency
