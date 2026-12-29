import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import ROOT, Settings
from src.retrieval.dataset import load_jobs
from src.retrieval.engine import HybridSearchEngine
from src.retrieval.models import JobPosting

SMALL = ROOT / "data" / "fixtures" / "jobs_small.jsonl"


@pytest.fixture(scope="session")
def small_jobs():
    return load_jobs(SMALL)


@pytest.fixture(scope="session")
def engine(small_jobs):
    return HybridSearchEngine(small_jobs)


@pytest.fixture
def settings(tmp_path):
    return Settings(embedding_provider="local-hash", data_path=SMALL,
                    results_dir=tmp_path / "results", cache_dir=tmp_path / "cache")


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def make_job():
    def build(job_id="a", **changes):
        base = dict(
            id=job_id, title="Data Engineer", company="Acme", location="Berlin, Germany",
            remote=False, salary_min=80_000, salary_max=100_000, skills=["Python", "Spark"],
            description="Build pipelines. Work with Spark every day.", posted_at="2026-01-02")
        return JobPosting(**(base | changes))
    return build
