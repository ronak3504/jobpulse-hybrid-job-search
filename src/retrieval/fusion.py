"""Weighted Reciprocal Rank Fusion and repost detection."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from .models import JobPosting
from .text import tokenize

_ABBREVIATIONS = {"sr": "senior", "jr": "junior", "sr.": "senior", "jr.": "junior"}
_DECORATION = re.compile(r"\((?:remote|on-?site|hybrid)\)", re.IGNORECASE)


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[int]], weights: Mapping[str, float], k: int = 60
) -> list[tuple[int, float]]:
    """score(d) = sum over rankers of weight / (k + rank). Ties go to the lower index."""
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: dict[int, float] = {}
    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)
        if weight < 0:
            raise ValueError("weights must be >= 0")
        if weight == 0:
            continue
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def posting_key(job: JobPosting) -> tuple[str, str, str]:
    title = _DECORATION.sub(" ", job.title).lower()
    words = [_ABBREVIATIONS.get(w, w) for w in re.findall(r"[\w+#.]+", title)]
    return " ".join(words), job.company.lower().strip(), job.location.lower().strip()


def is_repost(a: JobPosting, b: JobPosting, threshold: float = 0.8) -> bool:
    """Same title, company and location, and nearly the same description.

    The description check keeps two genuinely different openings that share a
    title at one company from being merged.
    """
    if posting_key(a) != posting_key(b):
        return False
    left, right = set(tokenize(a.description)), set(tokenize(b.description))
    union = left | right
    return not union or len(left & right) / len(union) >= threshold


def deduplicate(
    ranked: Sequence[tuple[int, float]], jobs: Sequence[JobPosting]
) -> list[tuple[int, float, list[int]]]:
    """Keep the best-ranked copy of each posting and record the copies it absorbed."""
    kept: list[tuple[int, float, list[int]]] = []
    by_key: dict[tuple[str, str, str], list[int]] = {}
    for doc, score in ranked:
        slots = by_key.setdefault(posting_key(jobs[doc]), [])
        match = next((s for s in slots if is_repost(jobs[kept[s][0]], jobs[doc])), None)
        if match is None:
            slots.append(len(kept))
            kept.append((doc, score, []))
        else:
            kept[match][2].append(doc)
    return kept
