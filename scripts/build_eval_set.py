"""Build the frozen fixtures and labelled queries. Run once; the outputs are committed.

Queries are handwritten. Labels come from the structured attributes in each
rule below (role family via its titles, place, duty sentence, skills, remote,
salary), never from any retriever's output. Reposts of a relevant posting are
listed in the same group, so finding any copy counts once.

    python -m scripts.build_eval_set
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.retrieval.dataset import generate_with_groups, write_jobs
from src.retrieval.models import JobPosting
from src.retrieval.taxonomy import FAMILY_BY_KEY

ROOT = Path(__file__).resolve().parent.parent
JOBS = ROOT / "data" / "fixtures" / "jobs_eval.jsonl"
SMALL = ROOT / "data" / "fixtures" / "jobs_small.jsonl"
QUERIES = ROOT / "data" / "eval" / "queries.jsonl"
MANIFEST = ROOT / "data" / "eval" / "manifest.json"

# (category, conversation turns, relevance rule)
CASES: list[tuple[str, list[str], dict]] = [
    # Titles and places as the postings write them.
    ("keyword", ["Data Engineer in Berlin"], {"family": "data_engineer", "place": "Berlin"}),
    ("keyword", ["Android Developer London"], {"family": "mobile_android", "place": "London"}),
    ("keyword", ["Site Reliability Engineer, India"], {"family": "sre", "place": "India"}),
    ("keyword", ["Product Manager in Toronto"], {"family": "product_manager", "place": "Toronto"}),
    ("keyword", ["QA Engineer in Bengaluru"], {"family": "qa", "place": "Bengaluru"}),
    ("keyword", ["Firmware Engineer Germany"], {"family": "embedded", "place": "Germany"}),
    ("keyword", ["Security Engineer in New York"], {"family": "security", "place": "New York"}),
    ("keyword", ["Blockchain Engineer Singapore"], {"family": "blockchain", "place": "Singapore"}),
    # Skills narrow the role.
    ("skills", ["backend engineer with Kafka and Go"], {"family": "backend", "skills": ["Kafka", "Go"]}),
    ("skills", ["frontend developer who knows Vue and TypeScript"], {"family": "frontend", "skills": ["Vue", "TypeScript"]}),
    ("skills", ["data engineer using dbt, Airflow and Snowflake"], {"family": "data_engineer", "skills": ["dbt", "Airflow", "Snowflake"]}),
    ("skills", ["data scientist causal inference and A/B testing"], {"family": "data_scientist", "skills": ["Causal Inference", "A/B Testing"]}),
    ("skills", ["computer vision with CUDA and ONNX"], {"family": "cv_engineer", "skills": ["CUDA", "ONNX"]}),
    ("skills", ["platform engineer terraform ansible jenkins"], {"family": "devops", "skills": ["Terraform", "Ansible", "Jenkins"]}),
    # Described by the work, in words the postings mostly do not use.
    ("paraphrase", ["I want to stop card scams using predictive models"], {"duty": "flag fraudulent transactions"}),
    ("paraphrase", ["teaching self-driving cars to see"], {"duty": "autonomous vehicles"}),
    ("paraphrase", ["writing software that runs on tiny gadgets with limited power"], {"duty": "battery-powered sensors"}),
    ("paraphrase", ["chatbots that answer staff questions from company files"], {"duty": "retrieval-augmented question answering"}),
    ("paraphrase", ["speaking to customers to decide the next features"], {"duty": "turn findings into a roadmap"}),
    ("paraphrase", ["ethical hacker finding weaknesses in software"], {"duty": "Hunt for vulnerabilities"}),
    ("paraphrase", ["predicting which subscribers will leave"], {"duty": "churn and lifetime-value"}),
    ("paraphrase", ["making websites load faster"], {"duty": "Improve page load speed"}),
    ("paraphrase", ["online gaming networking and player pairing"], {"duty": "multiplayer matchmaking"}),
    ("paraphrase", ["being woken at night to fix outages and writing up what went wrong"], {"duty": "blameless postmortems"}),
    ("paraphrase", ["getting a site to appear higher on search engines"], {"duty": "Grow organic traffic"}),
    ("paraphrase", ["watching people use an app to improve its design"], {"duty": "Run usability studies"}),
    # Synonyms or abbreviations plus a place.
    ("synonym", ["iphone app programmer in the UK"], {"family": "mobile_ios", "place": "UK"}),
    ("synonym", ["web3 developer in the USA"], {"family": "blockchain", "place": "USA"}),
    ("synonym", ["infosec jobs in India"], {"family": "security", "place": "India"}),
    ("synonym", ["LLM engineer in Bangalore"], {"family": "nlp_engineer", "place": "Bengaluru"}),
    ("synonym", ["software tester in NYC"], {"family": "qa", "place": "New York"}),
    ("synonym", ["video game programmer in Canada"], {"family": "game", "place": "Canada"}),
    # Hard constraints that ranking alone cannot enforce.
    ("constraint", ["remote machine learning engineer in the USA paying at least $200k"],
     {"family": "ml_engineer", "place": "USA", "remote": True, "min_salary": 200_000}),
    ("constraint", ["on-site devops engineer in Germany"], {"family": "devops", "place": "Germany", "remote": False}),
    ("constraint", ["remote data analyst, minimum $90k"], {"family": "data_analyst", "remote": True, "min_salary": 90_000}),
    ("constraint", ["remote UX designer in the UK"], {"family": "ux_designer", "place": "UK", "remote": True}),
    # Later turns refine or replace earlier ones.
    ("multi_turn", ["I'm looking for backend engineer roles", "only in the USA", "remote please"],
     {"family": "backend", "place": "USA", "remote": True}),
    ("multi_turn", ["data scientist jobs in London", "actually make it India instead"],
     {"family": "data_scientist", "place": "India"}),
    ("multi_turn", ["frontend developer with React", "at least $130k"],
     {"family": "frontend", "skills": ["React"], "min_salary": 130_000}),
    ("multi_turn", ["sales jobs in Germany", "Actually, look for customer support specialist jobs instead"],
     {"family": "support", "place": "Germany"}),
]


def is_relevant(job: JobPosting, rule: dict) -> bool:
    if "family" in rule:
        titles = FAMILY_BY_KEY[rule["family"]].titles
        if not any(job.title in {lv + t for lv in ("", "Junior ", "Senior ", "Staff ")} for t in titles):
            return False
    return (
        ("place" not in rule or rule["place"] in job.location.split(", "))
        and ("duty" not in rule or rule["duty"].lower() in job.description.lower())
        and set(rule.get("skills", ())) <= set(job.skills)
        and ("remote" not in rule or job.remote == rule["remote"])
        and job.salary_max >= rule.get("min_salary", 0)
    )


def main() -> None:
    small, _ = generate_with_groups(200, seed=7, id_prefix="small")
    write_jobs(small, SMALL)
    jobs, repost_of = generate_with_groups(2000, seed=11, id_prefix="eval")
    copies: dict[str, list[str]] = {}
    for copy, original in repost_of.items():
        copies.setdefault(original, []).append(copy)

    lines = []
    for number, (category, turns, rule) in enumerate(CASES, 1):
        relevant = [
            [job.id, *copies.get(job.id, [])]
            for job in jobs if job.id not in repost_of and is_relevant(job, rule)
        ]
        if not relevant:
            raise SystemExit(f"no relevant postings for {turns}")
        print(f"q{number:02d} {category:<10} relevant={len(relevant):>3}  {' | '.join(turns)}")
        lines.append(json.dumps({"id": f"q{number:02d}", "category": category, "turns": turns,
                                 "rule": rule, "relevant": relevant}))
    QUERIES.parent.mkdir(parents=True, exist_ok=True)
    QUERIES.write_bytes(("\n".join(lines) + "\n").encode())
    digest = {
        "jobs_sha256": write_jobs(jobs, JOBS),
        "queries_sha256": hashlib.sha256(QUERIES.read_bytes()).hexdigest(),
    }
    MANIFEST.write_bytes((json.dumps(digest, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
