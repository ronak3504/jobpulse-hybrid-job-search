"""Hybrid search: filter, BM25, FAISS, weighted RRF, deduplication."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np

from .bm25 import BM25Index
from .dense import DenseIndex
from .embeddings import EmbedderChoice, load_embedder
from .fusion import deduplicate, reciprocal_rank_fusion
from .models import JobHit, JobPosting, Latency, Mode, SearchFilters, SearchResult, StageScore
from .taxonomy import canonical_location, canonical_skill

log = logging.getLogger(__name__)


class HybridSearchEngine:
    def __init__(
        self,
        jobs: Sequence[JobPosting],
        choice: EmbedderChoice | None = None,
        *,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        rrf_k: int = 60,
        pool: int = 100,
        cache_dir: Path | None = None,
    ) -> None:
        if not jobs:
            raise ValueError("at least one posting is required")
        self.jobs = list(jobs)
        self.choice = choice or load_embedder("local-hash")
        self.bm25_weight, self.dense_weight = bm25_weight, dense_weight
        self.rrf_k, self.pool = rrf_k, pool

        texts = [job.search_text() for job in self.jobs]
        self._bm25 = BM25Index(texts)
        self._dense = DenseIndex(self._embed_corpus(texts, cache_dir))

        self._remote = np.array([job.remote for job in self.jobs])
        self._salary_max = np.array([job.salary_max for job in self.jobs])
        self._places = [
            {part.strip().lower() for part in job.location.split(",")} | {job.location.lower()}
            for job in self.jobs
        ]
        self._skills = [{skill.lower() for skill in job.skills} for job in self.jobs]

    def _embed_corpus(self, texts: list[str], cache_dir: Path | None) -> np.ndarray:
        embedder = self.choice.embedder
        if cache_dir is None:
            return embedder.encode(texts)
        digest = hashlib.sha256(f"{embedder.version}|{embedder.dim}".encode())
        for text in texts:
            digest.update(text.encode() + b"\0")
        path = cache_dir / f"{embedder.name}-{digest.hexdigest()[:20]}.npy"
        shape = (len(texts), embedder.dim)
        if path.exists():
            try:
                cached = np.load(path, allow_pickle=False)
                if cached.shape == shape:
                    return cached
            except (OSError, ValueError, EOFError) as exc:
                log.warning("ignoring unreadable embedding cache %s: %s", path, exc)
        vectors = embedder.encode(texts)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
            with os.fdopen(fd, "wb") as handle:
                np.save(handle, vectors)
            os.replace(tmp, path)
        except OSError as exc:
            log.warning("could not write embedding cache: %s", exc)
        return vectors

    def _mask(self, filters: SearchFilters) -> np.ndarray | None:
        if not filters.active:
            return None
        mask = np.ones(len(self.jobs), dtype=bool)
        if filters.remote is not None:
            mask &= self._remote == filters.remote
        if filters.min_salary is not None:
            mask &= self._salary_max >= filters.min_salary
        if filters.locations:
            wanted = {canonical_location(place).lower() for place in filters.locations}
            mask &= np.array([bool(wanted & places) for places in self._places])
        if filters.skills:
            needed = {canonical_skill(skill).lower() for skill in filters.skills}
            mask &= np.array([needed <= skills for skills in self._skills])
        return mask

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: SearchFilters | None = None,
        mode: Mode = "hybrid",
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        rrf_k: int | None = None,
    ) -> SearchResult:
        weights = {
            "bm25": self.bm25_weight if bm25_weight is None else bm25_weight,
            "dense": self.dense_weight if dense_weight is None else dense_weight,
        }
        pool = max(self.pool, top_k * 5)
        start = perf_counter()
        mask = self._mask(filters or SearchFilters())
        eligible = len(self.jobs) if mask is None else int(mask.sum())
        t_filter = perf_counter()

        lexical = self._bm25.search(query, pool, mask) if mode != "dense" and eligible else []
        t_bm25 = perf_counter()

        run_dense = mode != "bm25" and eligible > 0
        vector = self.choice.embedder.encode([query])[0] if run_dense else None
        t_embed = perf_counter()
        semantic = self._dense.search(vector, pool, mask) if vector is not None else []
        t_faiss = perf_counter()

        fused = reciprocal_rank_fusion(
            {"bm25": [d for d, _ in lexical], "dense": [d for d, _ in semantic]},
            weights if mode == "hybrid" else {},
            self.rrf_k if rrf_k is None else rrf_k,
        )
        unique = deduplicate(fused, self.jobs)
        t_end = perf_counter()

        bm25_by_doc = {d: StageScore(rank=r, score=s) for r, (d, s) in enumerate(lexical, 1)}
        dense_by_doc = {d: StageScore(rank=r, score=s) for r, (d, s) in enumerate(semantic, 1)}
        hits = [
            JobHit(
                rank=rank, job=self.jobs[doc], rrf_score=score,
                bm25=bm25_by_doc.get(doc), dense=dense_by_doc.get(doc),
                duplicate_ids=[self.jobs[d].id for d in duplicates],
            )
            for rank, (doc, score, duplicates) in enumerate(unique[:top_k], 1)
        ]
        return SearchResult(
            query=query, mode=mode, hits=hits, eligible_jobs=eligible,
            corpus_size=len(self.jobs), duplicates_collapsed=len(fused) - len(unique),
            embedding_provider=self.choice.embedder.name,
            latency=Latency(
                filter_ms=(t_filter - start) * 1e3, bm25_ms=(t_bm25 - t_filter) * 1e3,
                embed_ms=(t_embed - t_bm25) * 1e3, faiss_ms=(t_faiss - t_embed) * 1e3,
                fusion_ms=(t_end - t_faiss) * 1e3, total_ms=(t_end - start) * 1e3,
            ),
        )
