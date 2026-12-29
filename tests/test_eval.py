import json

import pytest

from src.agent.providers import Completion, StubProvider
from src.eval.harness import (
    FrozenSetError,
    build_eval_engine,
    load_latest,
    load_queries,
    pick_queries,
    run_eval,
    save_report,
    verify_frozen_set,
)
from src.eval.metrics import recall_at_k, reciprocal_rank
from src.retrieval.dataset import load_jobs
from src.retrieval.embeddings import load_embedder
from src.retrieval.models import JobHit


@pytest.fixture(scope="module")
def eval_engine():
    return build_eval_engine(load_embedder("local-hash"))


@pytest.fixture
def hits(make_job):
    def build(*ids, duplicates=None):
        return [JobHit(rank=i, job=make_job(x), rrf_score=0.1, bm25=None, dense=None,
                       duplicate_ids=(duplicates or {}).get(x, [])) for i, x in enumerate(ids, 1)]
    return build


def test_recall_at_5(hits):
    assert recall_at_k(hits("a", "x", "b"), [["a"], ["b"], ["c"], ["d"]]) == 0.5
    assert recall_at_k(hits("x", "x", "x", "x", "x", "a"), [["a"]]) == 0
    assert recall_at_k(hits(*"abcde"), [[c] for c in "abcdefgh"]) == 1  # capped at k


def test_reposts_count_once(hits):
    assert recall_at_k(hits("a", "a2"), [["a", "a2"], ["b"]]) == 0.5
    assert recall_at_k(hits("z", duplicates={"z": ["a"]}), [["a"]]) == 1


def test_reciprocal_rank(hits):
    assert reciprocal_rank(hits("x", "a"), [["a"]]) == 0.5
    assert reciprocal_rank(hits(*"xxxxxxxxxx", "a"), [["a"]]) == 0


def test_frozen_set_is_intact_and_labels_resolve():
    verify_frozen_set()
    from scripts.build_eval_set import is_relevant
    from src.eval.harness import JOBS_PATH
    jobs = {j.id: j for j in load_jobs(JOBS_PATH)}
    queries = load_queries()
    assert len(queries) == len({q.id for q in queries}) == 40
    for query in queries:
        for group in query.relevant:
            assert is_relevant(jobs[group[0]], query.rule) and all(i in jobs for i in group)


def test_changed_queries_are_refused(tmp_path):
    changed = tmp_path / "queries.jsonl"
    changed.write_text("{}\n")
    with pytest.raises(FrozenSetError):
        verify_frozen_set(queries=changed)


def test_bounded_subset_spans_categories():
    queries = load_queries()
    subset = pick_queries(queries, 10)
    assert len(subset) == 10 and len({q.category for q in subset}) == 6
    assert pick_queries(queries, None) == queries


def test_full_run_quality_and_round_trip(eval_engine, tmp_path):
    report = run_eval(eval_engine, StubProvider())
    assert report.queries_evaluated == 40 and report.agent_turns == 45
    # Regression floors, set a little under the recorded local-hash numbers.
    assert report.recall_at_5 >= 0.50 and report.mrr >= 0.62
    assert report.agent.recall_at_5 >= 0.60
    assert report.schema_compliance_rate == report.grounding_rate == 1
    assert all(f.recall_at_5 < 1 for f in report.failures)
    save_report(report, tmp_path)
    assert load_latest(tmp_path) == report
    assert json.loads((tmp_path / "latest.json").read_text())["mrr"] == report.mrr


def test_compliance_rate_drops_for_a_bad_model(eval_engine):
    class HalfBroken(StubProvider):
        turns = 0

        def complete(self, messages, *, final):
            if final and "invalid" not in messages[-1]["content"]:
                self.turns += 1
                if self.turns % 2:
                    return Completion(content='{"reply": 1}')
            elif final:
                messages = [m for m in messages[:-2]]
            return super().complete(messages, final=final)

    report = run_eval(eval_engine, HalfBroken(), limit=8)
    assert 0 < report.schema_compliance_rate < 1
    assert report.compliance_failures and report.compliance_failures[0].payload == "final_answer"
