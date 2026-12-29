"""Ranking metrics over groups of interchangeable (reposted) ids."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.retrieval.models import JobHit

from .schemas import Percentiles

Groups = Sequence[Sequence[str]]


def matched_group(hit: JobHit, relevant: Groups) -> int | None:
    ids = {hit.job.id, *hit.duplicate_ids}
    return next((i for i, group in enumerate(relevant) if ids & set(group)), None)


def recall_at_k(hits: Sequence[JobHit], relevant: Groups, k: int = 5) -> float:
    """Distinct relevant postings in the top k, over min(k, number relevant).

    The cap keeps 1.0 reachable when more than k postings are relevant.
    """
    if not relevant or k < 1:
        raise ValueError("relevant must be non-empty and k positive")
    found = {matched_group(hit, relevant) for hit in hits[:k]} - {None}
    return len(found) / min(k, len(relevant))


def reciprocal_rank(hits: Sequence[JobHit], relevant: Groups, depth: int = 10) -> float:
    for rank, hit in enumerate(hits[:depth], 1):
        if matched_group(hit, relevant) is not None:
            return 1 / rank
    return 0.0


def percentiles(values: Sequence[float]) -> Percentiles:
    p50, p95 = np.percentile(np.asarray(values, dtype=float), [50, 95])
    return Percentiles(p50=round(float(p50), 3), p95=round(float(p95), 3))


def mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
