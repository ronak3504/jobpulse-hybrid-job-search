"""Settings read from the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    embedding_provider: str = "minilm"
    llm_provider: str = "stub"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_timeout: float = 60.0
    openai_api_key: str | None = None
    data_path: Path = ROOT / "data" / "jobs_10k.jsonl"
    results_dir: Path = ROOT / "results"
    cache_dir: Path = ROOT / ".cache"
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.embedding_provider not in ("minilm", "local-hash"):
            raise ValueError("EMBEDDING_PROVIDER must be minilm or local-hash")
        if self.llm_provider not in ("stub", "local", "openai"):
            raise ValueError("LLM_PROVIDER must be stub, local or openai")
        if min(self.bm25_weight, self.dense_weight) < 0 or not self.bm25_weight + self.dense_weight:
            raise ValueError("fusion weights must be >= 0 and not both zero")
        if self.rrf_k < 1:
            raise ValueError("RRF_K must be >= 1")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        # Compose passes unset variables through as empty strings: treat those as unset.
        get = lambda key: env.get(key, "").strip() or None  # noqa: E731
        return cls(
            embedding_provider=get("EMBEDDING_PROVIDER") or "minilm",
            llm_provider=get("LLM_PROVIDER") or "stub",
            llm_model=get("LLM_MODEL"),
            llm_base_url=get("LLM_BASE_URL"),
            llm_timeout=float(get("LLM_TIMEOUT") or 60),
            openai_api_key=get("OPENAI_API_KEY"),
            data_path=Path(get("DATA_PATH") or cls.data_path),
            results_dir=Path(get("RESULTS_DIR") or cls.results_dir),
            cache_dir=Path(get("CACHE_DIR") or cls.cache_dir),
            bm25_weight=float(get("BM25_WEIGHT") or 1),
            dense_weight=float(get("DENSE_WEIGHT") or 1),
            rrf_k=int(get("RRF_K") or 60),
        )
