"""Run retrieval and the agent over the frozen labelled set."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from src.agent.agent import JobAgent
from src.agent.memory import Session
from src.agent.providers import LLMProvider
from src.config import ROOT
from src.retrieval.dataset import load_jobs
from src.retrieval.embeddings import EmbedderChoice
from src.retrieval.engine import HybridSearchEngine
from src.retrieval.models import JobHit

from .metrics import matched_group, mean, percentiles, recall_at_k, reciprocal_rank
from .schemas import (
    ComplianceFailure,
    EvalQuery,
    EvalReport,
    FailureCase,
    LatencySummary,
    RankingMetrics,
    RetrievedJob,
)

JOBS_PATH = ROOT / "data" / "fixtures" / "jobs_eval.jsonl"
QUERIES_PATH = ROOT / "data" / "eval" / "queries.jsonl"
MANIFEST_PATH = ROOT / "data" / "eval" / "manifest.json"
LATEST = "latest.json"


class FrozenSetError(RuntimeError):
    """The evaluation files do not match their recorded checksums."""


def verify_frozen_set(
    jobs: Path = JOBS_PATH, queries: Path = QUERIES_PATH, manifest: Path = MANIFEST_PATH
) -> dict[str, str]:
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    for key, path in (("jobs_sha256", jobs), ("queries_sha256", queries)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[key]:
            raise FrozenSetError(f"{path.name} does not match {manifest.name}")
    return expected


def load_queries(path: Path = QUERIES_PATH) -> list[EvalQuery]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalQuery.model_validate_json(line) for line in lines if line.strip()]


def build_eval_engine(
    choice: EmbedderChoice, cache_dir: Path | None = None, **fusion
) -> HybridSearchEngine:
    return HybridSearchEngine(load_jobs(JOBS_PATH), choice, cache_dir=cache_dir, **fusion)


def pick_queries(queries: Sequence[EvalQuery], limit: int | None) -> list[EvalQuery]:
    """An evenly spaced subset, so a bounded run still covers every category."""
    if limit is None or limit >= len(queries):
        return list(queries)
    return [queries[i * len(queries) // limit] for i in range(limit)]


def _failure(query: EvalQuery, hits: Sequence[JobHit]) -> FailureCase | None:
    recall = recall_at_k(hits, query.relevant)
    if recall == 1:
        return None
    return FailureCase(
        query_id=query.id, category=query.category, query=" | ".join(query.turns),
        recall_at_5=round(recall, 4), reciprocal_rank=round(reciprocal_rank(hits, query.relevant), 4),
        relevant_total=len(query.relevant),
        top_5=[RetrievedJob(job_id=h.job.id, title=h.job.title, location=h.job.location,
                            relevant=matched_group(h, query.relevant) is not None)
               for h in hits[:5]],
    )


def _metrics(pairs: Sequence[tuple[EvalQuery, Sequence[JobHit]]]) -> RankingMetrics:
    return RankingMetrics(
        recall_at_5=mean([recall_at_k(hits, q.relevant) for q, hits in pairs]),
        mrr=mean([reciprocal_rank(hits, q.relevant) for q, hits in pairs]))


def run_eval(
    engine: HybridSearchEngine, provider: LLMProvider, limit: int | None = None
) -> EvalReport:
    digests = verify_frozen_set()
    all_queries = load_queries()
    queries = pick_queries(all_queries, limit)
    engine.search("warm up")  # keep one-off initialisation out of the latency figures

    results = {
        mode: [(q, engine.search(" ".join(q.turns), mode=mode)) for q in queries]
        for mode in ("bm25", "dense", "hybrid")
    }
    ranked = {mode: [(q, r.hits) for q, r in rows] for mode, rows in results.items()}
    hybrid = ranked["hybrid"]

    agent = JobAgent(engine, provider)
    agent_ranked: list[tuple[EvalQuery, list[JobHit]]] = []
    turn_ms: list[float] = []
    compliant: list[float] = []
    grounded: list[float] = []
    compliance_failures: list[ComplianceFailure] = []
    for query in queries:
        now = time.time()
        session = Session(query.id, now, now)
        hits: list[JobHit] = []
        for number, text in enumerate(query.turns, 1):
            turn = agent.chat(session, text, now)
            hits = [match.hit for match in turn.matches]
            turn_ms.append(turn.total_ms)
            compliant.append(float(turn.schema_report.compliant))
            grounded.append(float(turn.grounding.grounded))
            compliance_failures += [
                ComplianceFailure(query_id=query.id, turn=number, payload=c.payload,
                                  error=c.error or "invalid")
                for c in turn.schema_report.checks if not c.valid]
        agent_ranked.append((query, hits))

    headline = _metrics(hybrid)
    stages = [r.latency for _, r in results["hybrid"]]
    categories = dict.fromkeys(q.category for q in queries)
    return EvalReport(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        embedding_provider=engine.choice.embedder.name,
        llm_provider=provider.name, llm_model=provider.model,
        corpus_size=len(engine.jobs), queries_evaluated=len(queries), queries_total=len(all_queries),
        **digests,
        recall_at_5=headline.recall_at_5, mrr=headline.mrr,
        schema_compliance_rate=mean(compliant), grounding_rate=mean(grounded),
        by_mode={mode: _metrics(pairs) for mode, pairs in ranked.items()},
        by_category={c: _metrics([p for p in hybrid if p[0].category == c]) for c in categories},
        agent=_metrics(agent_ranked), agent_turns=len(turn_ms),
        latency=LatencySummary(
            bm25_ms=percentiles([s.bm25_ms for s in stages]),
            embed_ms=percentiles([s.embed_ms for s in stages]),
            faiss_ms=percentiles([s.faiss_ms for s in stages]),
            fusion_ms=percentiles([s.fusion_ms for s in stages]),
            search_total_ms=percentiles([s.total_ms for s in stages]),
            agent_turn_ms=percentiles(turn_ms)),
        failures=[f for q, hits in hybrid if (f := _failure(q, hits))],
        agent_failures=[f for q, hits in agent_ranked if (f := _failure(q, hits))],
        compliance_failures=compliance_failures,
    )


def save_report(report: EvalReport, results_dir: Path) -> Path:
    """Write a timestamped copy, then atomically replace latest.json."""
    results_dir.mkdir(parents=True, exist_ok=True)
    body = report.model_dump_json(indent=2) + "\n"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    path = results_dir / f"eval-{report.embedding_provider}-{stamp}.json"
    path.write_text(body, encoding="utf-8")
    fd, tmp = tempfile.mkstemp(dir=results_dir, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(body)
    os.chmod(tmp, 0o644)
    os.replace(tmp, results_dir / LATEST)
    return path


def load_latest(results_dir: Path) -> EvalReport | None:
    path = results_dir / LATEST
    if not path.exists():
        return None
    return EvalReport.model_validate_json(path.read_bytes())
