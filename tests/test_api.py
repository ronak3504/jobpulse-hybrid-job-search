import re
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.agent.providers import ProviderError
from src.api.app import create_app
from src.api.schemas import ChatResponse, HealthResponse, SessionResponse
from src.config import ROOT
from src.eval.schemas import EvalReport
from src.retrieval.models import SearchResult


def test_health(client):
    health = HealthResponse.model_validate_json(client.get("/health").content)
    assert health.corpus_size == 200 and health.embedding_provider == "local-hash"
    assert health.llm_provider == "stub" and health.embedding_fallback is None


def test_search_with_filters(client):
    response = client.post("/search", json={
        "query": "python engineer", "top_k": 5, "filters": {"remote": True}})
    result = SearchResult.model_validate_json(response.content)
    assert response.status_code == 200 and 0 < len(result.hits) <= 5
    assert all(h.job.remote for h in result.hits)
    assert all(h.bm25 or h.dense for h in result.hits)


@pytest.mark.parametrize("body", [
    {}, {"query": "  "}, {"query": "x", "top_k": 0}, {"query": "x", "top_k": "5"},
    {"query": "x", "extra": 1}, {"query": "x", "mode": "magic"}, {"query": "x" * 2001},
    {"query": "x", "bm25_weight": 0, "dense_weight": 0}, {"query": "x", "filters": {"remote": "yes"}},
])
def test_search_rejects_bad_input(client, body):
    assert client.post("/search", json=body).status_code == 422


def test_chat_session_lifecycle(client):
    first = ChatResponse.model_validate_json(
        client.post("/chat", json={"message": "Data analyst with SQL"}).content)
    second = ChatResponse.model_validate_json(client.post(
        "/chat", json={"message": "remote only", "session_id": first.session_id}).content)
    assert (first.turn, second.turn) == (1, 2)
    assert second.preferences.skills == ["SQL"] and second.preferences.remote is True
    url = f"/sessions/{first.session_id}"
    stored = SessionResponse.model_validate_json(client.get(url).content)
    assert stored.turns == 2 and stored.preferences == second.preferences
    assert stored.last_match_ids == [m.hit.job.id for m in second.matches]
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == client.delete(url).status_code == 404


def test_sessions_are_isolated_under_concurrency(client):
    def talk(i):
        body = {"message": f"at least ${50 + i}k", "session_id": f"s{i}"}
        return client.post("/chat", json=body).json()["preferences"]["min_salary"]

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(talk, range(16))) == [(50 + i) * 1000 for i in range(16)]


def test_same_session_turns_are_serialised(client):
    def talk(_):
        return client.post("/chat", json={"message": "python", "session_id": "one"}).json()["turn"]

    with ThreadPoolExecutor(8) as pool:
        assert sorted(pool.map(talk, range(12))) == list(range(1, 13))


def test_chat_rejects_bad_session_id(client):
    assert client.post("/chat", json={"message": "x", "session_id": "../etc"}).status_code == 422


def test_provider_failure_is_a_502(settings):
    class Down:
        name = model = "down"

        def complete(self, messages, *, final):
            raise ProviderError("model endpoint unreachable")

    with TestClient(create_app(settings, Down())) as client:
        response = client.post("/chat", json={"message": "x"})
    assert response.status_code == 502 and response.json() == {"detail": "model endpoint unreachable"}


def test_eval_endpoints(client):
    assert client.get("/eval/latest").status_code == 404
    assert client.post("/eval/run", json={"limit": 41}).status_code == 422
    run = client.post("/eval/run", json={"limit": 4})
    assert run.status_code == 200
    report = EvalReport.model_validate_json(run.content)
    assert report.queries_evaluated == 4
    assert client.get("/eval/latest").json() == run.json()


def test_eval_run_refuses_to_overlap(client):
    lock = client.app.state.jobpulse.eval_lock
    with lock:
        assert client.post("/eval/run", json={"limit": 1}).status_code == 409
    assert not lock.locked()


def test_corrupt_report_is_a_clean_500(client, settings):
    settings.results_dir.mkdir()
    (settings.results_dir / "latest.json").write_text("{")
    assert client.get("/eval/latest").status_code == 500


def test_ui_is_served_with_its_assets(client):
    page = client.get("/")
    assert page.status_code == 200 and page.text == client.get("/ui").text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for path in re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text):
        assert client.get(path).status_code == 200
    assert client.get("/static/../src/config.py").status_code == 404


def test_ui_script_only_uses_ids_that_exist_and_no_html_injection():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'\$\("([\w-]+)"\)', script))
    assert used <= set(re.findall(r'id="([\w-]+)"', page))
    assert ".innerHTML" not in script and "insertAdjacentHTML" not in script
