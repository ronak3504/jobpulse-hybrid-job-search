"""Command line entry point.

    python -m src.eval                    # full frozen set
    python -m src.eval --benchmark        # latency over the 10,000-posting corpus
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import UTC, datetime

from src.agent.providers import build_provider
from src.config import Settings
from src.retrieval.dataset import generate_jobs, load_jobs, write_jobs
from src.retrieval.embeddings import load_embedder
from src.retrieval.engine import HybridSearchEngine

from .harness import build_eval_engine, load_queries, run_eval, save_report
from .metrics import percentiles
from .schemas import BenchmarkReport, EvalReport


def benchmark(settings: Settings, repeats: int) -> BenchmarkReport:
    if not settings.data_path.exists():
        write_jobs(generate_jobs(), settings.data_path)
    jobs = load_jobs(settings.data_path)
    choice = load_embedder(settings.embedding_provider)
    engine = HybridSearchEngine(jobs, choice, cache_dir=settings.cache_dir)
    engine.search("warm up")
    texts = [" ".join(q.turns) for q in load_queries()] * repeats
    rows = [engine.search(text).latency.model_dump() for text in texts]
    return BenchmarkReport(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        embedding_provider=choice.embedder.name, corpus_size=len(jobs), searches=len(rows),
        latency={stage: percentiles([row[stage] for row in rows]) for stage in rows[0]})


def print_report(report: EvalReport) -> None:
    print(f"embeddings={report.embedding_provider}  llm={report.llm_provider}/{report.llm_model}  "
          f"corpus={report.corpus_size}  queries={report.queries_evaluated}/{report.queries_total}")
    print(f"{'':<22}Recall@5     MRR")
    rows = [*report.by_mode.items(), ("agent (with filters)", report.agent)]
    for name, metrics in rows:
        print(f"{name:<22}{metrics.recall_at_5:>8.3f}{metrics.mrr:>8.3f}")
    print("hybrid by category")
    for name, metrics in report.by_category.items():
        print(f"  {name:<20}{metrics.recall_at_5:>8.3f}{metrics.mrr:>8.3f}")
    print(f"schema compliance {report.schema_compliance_rate:.1%}, grounding "
          f"{report.grounding_rate:.1%} over {report.agent_turns} agent turns")
    for stage, value in report.latency:
        print(f"  {stage:<18} p50 {value.p50:>8.2f} ms   p95 {value.p95:>8.2f} ms")
    print(f"hybrid queries below Recall@5 1.0: {len(report.failures)}; "
          f"agent: {len(report.agent_failures)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="JobPulse evaluation")
    parser.add_argument("--embedding-provider", choices=["minilm", "local-hash"])
    parser.add_argument("--limit", type=int, help="evaluate an evenly spaced subset")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    settings = Settings.from_env()
    if args.embedding_provider:
        settings = replace(settings, embedding_provider=args.embedding_provider)

    if args.benchmark:
        result = benchmark(settings, max(1, args.repeats))
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        path = settings.results_dir / f"benchmark-{result.embedding_provider}.json"
        path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(result.model_dump_json(indent=2))
    else:
        engine = build_eval_engine(
            load_embedder(settings.embedding_provider), settings.cache_dir,
            bm25_weight=settings.bm25_weight, dense_weight=settings.dense_weight,
            rrf_k=settings.rrf_k)
        report = run_eval(engine, build_provider(settings), args.limit)
        path = save_report(report, settings.results_dir)
        print_report(report)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
