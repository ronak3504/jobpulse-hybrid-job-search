import hashlib
import sys

import numpy as np
import pytest

from src.retrieval import embeddings
from src.retrieval.bm25 import BM25Index
from src.retrieval.dataset import dump_jsonl, generate_with_groups, load_jobs, write_jobs
from src.retrieval.dense import DenseIndex
from src.retrieval.embeddings import HashEmbedder, load_embedder
from src.retrieval.engine import HybridSearchEngine
from src.retrieval.models import SearchFilters
from src.retrieval.text import tokenize


def test_10k_dataset_is_reproducible():
    jobs, reposts = generate_with_groups()
    assert len(jobs) == len({j.id for j in jobs}) == 10_000
    assert 200 < len(reposts) < 400
    digest = hashlib.sha256(dump_jsonl(jobs).encode()).hexdigest()
    assert digest == "97f57790a2a1091a16fb408b6cf44767eda7ffe5e989d4efc8bc33be9d9ed75f"


def test_load_jobs_reports_the_bad_line(tmp_path, make_job):
    path = tmp_path / "jobs.jsonl"
    write_jobs([make_job()], path)
    path.write_text(path.read_text() + '{"id": "x"}\n')
    with pytest.raises(ValueError, match=":2: invalid posting"):
        load_jobs(path)


def test_load_jobs_rejects_repeated_ids(tmp_path, make_job):
    write_jobs([make_job(), make_job()], tmp_path / "jobs.jsonl")
    with pytest.raises(ValueError, match="duplicate posting ids"):
        load_jobs(tmp_path / "jobs.jsonl")


def test_tokenizer_keeps_technical_terms():
    assert tokenize("C++, C# and Node.js. Pipelines!") == ["c++", "c#", "node.js", "pipeline"]


def test_bm25_matches_hand_computed_score():
    index = BM25Index(["spark kafka", "spark", "excel"], k1=1.5, b=0.75)
    idf = np.log(1 + (3 - 1 + 0.5) / 1.5)
    norm = 1.5 * (0.25 + 0.75 * 2 / (4 / 3))
    assert index.search("kafka", 5) == [(0, pytest.approx(idf * 2.5 / (1 + norm), rel=1e-5))]


def test_bm25_ranking_mask_and_unknown_terms():
    index = BM25Index(["spark kafka", "spark", "excel"])
    assert [d for d, _ in index.search("spark", 5)] == [1, 0]
    assert [d for d, _ in index.search("spark", 5, np.array([True, False, True]))] == [0]
    assert index.search("cobol", 5) == []


def test_hash_embeddings_are_stable_and_normalised():
    vectors = HashEmbedder().encode(["Senior Python developer", "", "Senior Python developer"])
    assert vectors.shape == (3, 384) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), [1, 0, 1])
    assert np.array_equal(vectors[0], vectors[2])
    # Pinned across processes: Python's own hash() is salted, blake2b is not.
    assert embeddings._slot("w:python", 384) == embeddings._slot.__wrapped__("w:python", 384)
    assert hashlib.sha256(np.round(vectors[0], 4).tobytes()).hexdigest() == hashlib.sha256(
        np.round(HashEmbedder().encode(["senior PYTHON developer"])[0], 4).tobytes()).hexdigest()


def test_faiss_mask_is_applied_before_top_k():
    vectors = np.eye(20, 8, dtype=np.float32)
    vectors[:, 0] += np.linspace(1, 0, 20, dtype=np.float32)
    mask = np.zeros(20, dtype=bool)
    mask[[17, 19]] = True
    hits = DenseIndex(vectors).search(np.eye(1, 8, dtype=np.float32)[0], 5, mask)
    assert [d for d, _ in hits] == [17, 19]


def test_minilm_falls_back_when_it_cannot_load(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import fail
    choice = load_embedder("minilm")
    assert choice.embedder.name == "local-hash" and choice.requested == "minilm"
    assert "MiniLM unavailable" in choice.fallback_reason
    with pytest.raises(ValueError):
        load_embedder("other")


@pytest.mark.minilm
def test_real_minilm_understands_synonyms(monkeypatch):
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    choice = load_embedder("minilm")
    if choice.fallback_reason:
        pytest.skip("MiniLM weights are not cached")
    query, near, far = choice.embedder.encode(
        ["predict customers who cancel", "churn modelling", "firmware for sensors"])
    assert query.shape == (384,) and query @ near > query @ far


@pytest.mark.parametrize("filters, check", [
    (SearchFilters(remote=True), lambda j: j.remote),
    (SearchFilters(remote=False), lambda j: not j.remote),
    (SearchFilters(locations=["bangalore"]), lambda j: j.location == "Bengaluru, India"),
    (SearchFilters(locations=["India", "Berlin"]), lambda j: "India" in j.location or "Berlin" in j.location),
    (SearchFilters(min_salary=150_000), lambda j: j.salary_max >= 150_000),
    (SearchFilters(skills=["python", "Docker"]), lambda j: {"Python", "Docker"} <= set(j.skills)),
])
def test_filters_hold_for_every_hit(engine, small_jobs, filters, check):
    result = engine.search("engineer", top_k=50, filters=filters)
    assert result.hits and all(check(h.job) for h in result.hits)
    assert result.eligible_jobs == sum(map(check, small_jobs))


def test_impossible_filter_returns_nothing(engine):
    result = engine.search("engineer", filters=SearchFilters(locations=["Atlantis"]))
    assert result.hits == [] and result.eligible_jobs == 0


def test_hit_breakdown_reproduces_rrf_score(engine):
    result = engine.search("python kafka engineer", bm25_weight=2.0, dense_weight=0.5, rrf_k=10)
    for hit in result.hits:
        expected = (2.0 / (10 + hit.bm25.rank) if hit.bm25 else 0) + (
            0.5 / (10 + hit.dense.rank) if hit.dense else 0)
        assert hit.rrf_score == pytest.approx(expected)
    scores = [h.rrf_score for h in result.hits]
    assert scores == sorted(scores, reverse=True)


def test_single_ranker_modes(engine):
    assert all(h.dense is None for h in engine.search("python", mode="bm25").hits)
    assert all(h.bm25 is None for h in engine.search("python", mode="dense").hits)


def test_latency_stages_add_up(engine):
    stages = engine.search("python").latency.model_dump()
    total = stages.pop("total_ms")
    assert total > 0 and sum(stages.values()) == pytest.approx(total, abs=0.01)


def test_embedding_cache_is_reused_and_survives_corruption(tmp_path, small_jobs):
    HybridSearchEngine(small_jobs, cache_dir=tmp_path)
    [cached] = tmp_path.glob("*.npy")
    before = cached.stat().st_mtime_ns
    HybridSearchEngine(small_jobs, cache_dir=tmp_path)
    assert cached.stat().st_mtime_ns == before
    cached.write_bytes(b"broken")
    assert HybridSearchEngine(small_jobs, cache_dir=tmp_path).search("python").hits
