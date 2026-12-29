"""Schemas for preferences, tool calls, model output and grounded matches."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.retrieval.models import JobHit, SearchFilters, ShortText, StrictModel

PreferenceField = Literal["roles", "skills", "locations", "remote", "min_salary"]
EvidenceField = Literal["title", "company", "location", "remote", "salary", "skills", "description"]


class Preferences(StrictModel):
    """Everything the user has told us so far in this session."""

    roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    remote: bool | None = None
    min_salary: int | None = None

    def is_empty(self) -> bool:
        return self == Preferences()

    def to_filters(self) -> SearchFilters:
        """Location, remote and salary are hard filters; skills only affect ranking."""
        return SearchFilters(
            locations=self.locations, remote=self.remote, min_salary=self.min_salary
        )


class PreferencePatch(StrictModel):
    """Arguments of ``update_preferences``. Omitted or null fields stay unchanged."""

    clear: list[PreferenceField] = Field(
        default_factory=list, description="Fields to reset before applying the rest"
    )
    roles: list[ShortText] | None = Field(
        default=None, max_length=10, description="Replaces the wanted job titles")
    add_skills: list[ShortText] = Field(default_factory=list, max_length=20)
    remove_skills: list[ShortText] = Field(default_factory=list, max_length=20)
    locations: list[ShortText] | None = Field(
        default=None, max_length=20, description="Replaces the wanted cities or countries")
    remote: bool | None = Field(default=None, description="true remote only, false on-site only")
    min_salary: int | None = Field(default=None, ge=0, le=10_000_000, description="Annual USD")

    def is_empty(self) -> bool:
        return self == PreferencePatch()


class SearchJobsArgs(StrictModel):
    """Arguments of ``search_jobs``. Stored preferences are applied as filters."""

    query: str = Field(min_length=1, max_length=500, description="Role, skills and duties wanted")
    top_k: int = Field(default=5, ge=1, le=10)


class Evidence(StrictModel):
    field: EvidenceField
    quote: str = Field(description="Copied verbatim from that field of the posting")


class AnswerMatch(StrictModel):
    job_id: str
    reasoning: str = Field(description="Why this posting fits, using only facts it states")
    evidence: list[Evidence]


class AgentAnswer(StrictModel):
    """The model's final structured output, before grounding checks."""

    reply: str
    matches: list[AnswerMatch] = Field(description="Best first, only ids from search_jobs")


class RankedMatch(StrictModel):
    rank: int = Field(ge=1)
    hit: JobHit
    reasoning: str
    evidence: list[Evidence]
    matched_skills: list[str]
    missing_skills: list[str]


class ToolTrace(StrictModel):
    name: str
    arguments: str = Field(description="Raw JSON produced by the model")
    ok: bool
    result: str
    elapsed_ms: float = Field(ge=0)


class PayloadCheck(StrictModel):
    payload: str = Field(description="Tool name or final_answer")
    valid: bool
    error: str | None = None


class SchemaReport(StrictModel):
    """How the model's raw output fared against the schemas."""

    compliant: bool = Field(description="Every payload validated on the first attempt")
    checks: list[PayloadCheck]
    repaired: bool = Field(description="The final answer was valid only after a retry")
    fallback_used: bool = Field(description="Both attempts failed; template answer used")


class GroundingReport(StrictModel):
    grounded: bool = Field(description="No model claim had to be dropped or replaced")
    evidence_checked: int = Field(ge=0)
    evidence_rejected: int = Field(ge=0)
    unknown_job_ids: list[str]
    reasoning_replaced: int = Field(ge=0)


class ChatMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: str
