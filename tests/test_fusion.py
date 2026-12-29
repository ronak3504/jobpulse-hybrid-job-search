import pytest

from src.retrieval.dataset import generate_with_groups
from src.retrieval.engine import HybridSearchEngine
from src.retrieval.fusion import deduplicate, is_repost, reciprocal_rank_fusion


def test_rrf_formula_and_agreement_bonus():
    fused = dict(reciprocal_rank_fusion({"a": [1, 2], "b": [2, 3]}, {}, k=60))
    assert fused[1] == pytest.approx(1 / 61)
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert max(fused, key=fused.get) == 2


def test_rrf_weights_ties_and_zero_weight():
    rankings = {"a": [5], "b": [3]}
    assert [d for d, _ in reciprocal_rank_fusion(rankings, {})] == [3, 5]
    assert [d for d, _ in reciprocal_rank_fusion(rankings, {"a": 2.0})] == [5, 3]
    assert [d for d, _ in reciprocal_rank_fusion(rankings, {"b": 0})] == [5]


@pytest.mark.parametrize("kwargs", [{"weights": {"a": -1}}, {"weights": {}, "k": -1}])
def test_rrf_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": [1]}, **kwargs)


@pytest.mark.parametrize("title", ["SR. DATA ENGINEER", "Senior Data Engineer (On-site)"])
def test_cosmetic_title_changes_are_reposts(make_job, title):
    assert is_repost(make_job(title="Senior Data Engineer"), make_job("b", title=title))


@pytest.mark.parametrize("changes", [
    {"company": "Other"}, {"location": "Munich, Germany"}, {"title": "Senior Data Engineer"},
    {"description": "Lead a completely different team that maintains billing reports."},
])
def test_different_openings_are_kept(make_job, changes):
    assert not is_repost(make_job(), make_job("b", **changes))


def test_deduplicate_keeps_best_ranked_copy(make_job):
    jobs = [make_job("a"), make_job("b", company="Other"), make_job("c")]
    assert deduplicate([(2, 0.9), (1, 0.5), (0, 0.4)], jobs) == [(2, 0.9, [0]), (1, 0.5, [])]


def test_engine_collapses_a_known_repost():
    jobs, reposts = generate_with_groups(300, seed=5)
    copy, original = next(iter(reposts.items()))
    job = next(j for j in jobs if j.id == original)
    result = HybridSearchEngine(jobs).search(f"{job.title} {job.company} {job.location}", top_k=50)
    group = next(h for h in result.hits if original in (h.job.id, *h.duplicate_ids))
    assert copy in (group.job.id, *group.duplicate_ids)
    assert result.duplicates_collapsed >= 1
