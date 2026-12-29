"""Check model claims against the postings that were actually retrieved."""

from __future__ import annotations

from collections.abc import Sequence

from src.retrieval.models import JobHit, JobPosting
from src.retrieval.taxonomy import canonical_skill
from src.retrieval.text import tokenize

from .schemas import AgentAnswer, AnswerMatch, Evidence, GroundingReport, Preferences, RankedMatch


def field_text(job: JobPosting, name: str) -> str:
    if name == "skills":
        return ", ".join(job.skills)
    if name == "remote":
        return "remote" if job.remote else "on-site"
    if name == "salary":
        return f"${job.salary_min:,} - ${job.salary_max:,}"
    return getattr(job, name)


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def is_supported(job: JobPosting, evidence: Evidence) -> bool:
    quote = _squash(evidence.quote)
    if evidence.field == "skills":  # whole skills only: "Java" must not match "JavaScript"
        return quote in {_squash(s) for s in job.skills} or quote == _squash(", ".join(job.skills))
    return bool(quote) and quote in _squash(field_text(job, evidence.field))


def skill_overlap(job: JobPosting, preferences: Preferences) -> tuple[list[str], list[str]]:
    listed = {s.lower() for s in job.skills}
    matched = [s for s in preferences.skills if canonical_skill(s).lower() in listed]
    return matched, [s for s in preferences.skills if s not in matched]


def explain(job: JobPosting, preferences: Preferences, query: str = "") -> AnswerMatch:
    """Template reasoning built only from facts in the posting, including its gaps."""
    matched, missing = skill_overlap(job, preferences)
    evidence = [Evidence(field="title", quote=job.title)]
    parts = [f"{job.title} at {job.company} in {job.location}."]
    if matched:
        parts.append(f"Lists {', '.join(matched)} from your skills.")
        evidence += [
            Evidence(field="skills", quote=s) for s in job.skills
            if s.lower() in {m.lower() for m in matched}
        ]
    if missing:
        parts.append(f"Does not list {', '.join(missing)}.")
    if preferences.locations:
        evidence.append(Evidence(field="location", quote=job.location))
    if preferences.remote is not None:
        parts.append("It is remote." if job.remote else "It is on-site.")
        evidence.append(Evidence(field="remote", quote=field_text(job, "remote")))
    if preferences.min_salary is not None:
        band = field_text(job, "salary")
        parts.append(f"The band is {band}, against your minimum of ${preferences.min_salary:,}.")
        evidence.append(Evidence(field="salary", quote=band))
    terms = set(tokenize(query))
    sentences = [s.strip() for s in job.description.split(". ") if s.strip()]
    if terms and sentences:
        best = max(sentences, key=lambda s: len(terms & set(tokenize(s))))
        if terms & set(tokenize(best)):
            quote = best.rstrip(".")
            parts.append(f"From the posting: “{quote}”.")
            evidence.append(Evidence(field="description", quote=quote))
    return AnswerMatch(job_id=job.id, reasoning=" ".join(parts), evidence=evidence)


def ground_answer(
    answer: AgentAnswer, hits: Sequence[JobHit], preferences: Preferences, query: str
) -> tuple[list[RankedMatch], GroundingReport]:
    """Drop unknown jobs and unsupported quotes.

    If none of a match's quotes survive, its reasoning is replaced as well.
    Free-text reasoning with some valid evidence is kept, so this limits
    unsupported claims but does not prove every sentence.
    """
    by_id = {hit.job.id: hit for hit in hits}
    matches: list[RankedMatch] = []
    unknown: list[str] = []
    checked = rejected = replaced = 0
    for item in answer.matches:
        hit = by_id.pop(item.job_id, None)
        if hit is None:
            if item.job_id not in {m.hit.job.id for m in matches}:
                unknown.append(item.job_id)
            continue
        checked += len(item.evidence)
        evidence = [e for e in item.evidence if is_supported(hit.job, e)]
        rejected += len(item.evidence) - len(evidence)
        reasoning = item.reasoning.strip()
        if not evidence or not reasoning:
            template = explain(hit.job, preferences, query)
            reasoning, evidence = template.reasoning, template.evidence
            replaced += 1
        matched, missing = skill_overlap(hit.job, preferences)
        matches.append(RankedMatch(
            rank=len(matches) + 1, hit=hit, reasoning=reasoning, evidence=evidence,
            matched_skills=matched, missing_skills=missing,
        ))
    return matches, GroundingReport(
        grounded=not (unknown or rejected or replaced), evidence_checked=checked,
        evidence_rejected=rejected, unknown_job_ids=unknown, reasoning_replaced=replaced,
    )
