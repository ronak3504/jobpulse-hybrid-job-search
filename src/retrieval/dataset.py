"""Deterministic synthetic job-posting generator and JSONL loader.

    python -m src.retrieval.dataset --count 10000 --out data/jobs_10k.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import tempfile
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

from .models import JobPosting
from .taxonomy import LOCATIONS, ROLE_FAMILIES

DEFAULT_COUNT = 10_000
DEFAULT_SEED = 20_260_101
DUPLICATE_RATE = 0.03

_PREFIX = ("Blue", "North", "Bright", "Quant", "Nova", "Cedar", "Pixel", "Atlas", "Lumen",
           "Harbor", "Vertex", "Orchid", "Summit", "Delta", "Ember", "Willow", "Cobalt", "Juniper")
_SUFFIX = ("Labs", "Systems", "Health", "Pay", "Robotics", "Analytics", "Cloud", "Commerce",
           "Mobility", "Learning", "Energy", "Media", "Logistics", "Bank")
_INDUSTRY = {
    "Labs": "research tooling", "Systems": "enterprise software", "Health": "digital healthcare",
    "Pay": "online payments", "Robotics": "industrial robotics", "Analytics": "business analytics",
    "Cloud": "cloud hosting", "Commerce": "online retail", "Mobility": "ride sharing",
    "Learning": "education technology", "Energy": "renewable energy", "Media": "video streaming",
    "Logistics": "freight and delivery", "Bank": "consumer banking",
}
# (title prefix, salary multiplier, years phrase, weight)
_LEVELS = (("Junior ", 0.68, "0-2 years", 2), ("", 1.0, "3-5 years", 5),
           ("Senior ", 1.32, "5-8 years", 4), ("Staff ", 1.62, "8+ years", 1))
_BENEFITS = ("health insurance and a learning budget", "stock options and flexible hours",
             "generous parental leave", "a four-day week in summer", "relocation support")


def generate_with_groups(
    count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED, id_prefix: str = "job"
) -> tuple[list[JobPosting], dict[str, str]]:
    """Return postings and ``{repost id: original id}``.

    The mapping is ground truth for labels and tests. It is never stored on a
    posting, so the search pipeline has to detect reposts by itself.
    """
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    jobs: list[JobPosting] = []
    originals: list[JobPosting] = []
    repost_of: dict[str, str] = {}
    for i in range(count):
        job_id = f"{id_prefix}-{i:05d}"
        if originals and rng.random() < DUPLICATE_RATE:
            source = rng.choice(originals)
            repost_of[job_id] = source.id
            jobs.append(_repost(source, job_id, rng))
        else:
            job = _posting(job_id, rng)
            originals.append(job)
            jobs.append(job)
    return jobs, repost_of


def generate_jobs(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED) -> list[JobPosting]:
    return generate_with_groups(count, seed)[0]


def _posting(job_id: str, rng: random.Random) -> JobPosting:
    family = rng.choice(ROLE_FAMILIES)
    prefix, level_mult, years, _ = rng.choices(_LEVELS, weights=[lv[3] for lv in _LEVELS])[0]
    city, country, loc_mult = rng.choice(LOCATIONS)
    suffix = rng.choice(_SUFFIX)
    company = f"{rng.choice(_PREFIX)} {suffix}"
    remote = rng.random() < 0.35
    skills = rng.sample(family.skills, k=min(len(family.skills), rng.randint(4, 6)))
    duties = rng.sample(family.duties, k=2)
    middle = family.base_salary * level_mult * loc_mult * rng.uniform(0.9, 1.1)
    low = int(round(middle * 0.88, -3))
    high = int(round(middle * 1.14, -3))
    place = (f"This position is fully remote for people based in {country}." if remote
             else f"You will work from our {city} office.")
    description = (
        f"{company} builds {_INDUSTRY[suffix]} products. {duties[0]}. {duties[1]}. "
        f"You bring {years} of experience with {skills[0]}, {skills[1]} and {skills[2]}. "
        f"{place} We offer {rng.choice(_BENEFITS)}."
    )
    return JobPosting(
        id=job_id, title=prefix + rng.choice(family.titles), company=company,
        location=f"{city}, {country}", remote=remote, salary_min=low, salary_max=high,
        skills=skills, description=description, posted_at=_day(rng),
    )


def _day(rng: random.Random) -> str:
    return (date(2026, 1, 1) + timedelta(days=rng.randrange(180))).isoformat()


def _repost(source: JobPosting, job_id: str, rng: random.Random) -> JobPosting:
    """The same job as another board would list it: cosmetic changes only."""
    title = source.title
    style = rng.randrange(3)
    if style == 0:
        title = title.replace("Senior ", "Sr. ").replace("Junior ", "Jr. ")
    elif style == 1:
        title = title.upper()
    else:
        title = f"{title} ({'Remote' if source.remote else 'On-site'})"
    return source.model_copy(update={
        "id": job_id, "title": title, "posted_at": _day(rng),
        "description": source.description + " Apply today through our partner job board.",
    })


def dump_jsonl(jobs: Iterable[JobPosting]) -> str:
    return "".join(job.model_dump_json() + "\n" for job in jobs)


def write_jobs(jobs: Iterable[JobPosting], path: Path) -> str:
    """Write atomically and return the SHA-256 of the content."""
    data = dump_jsonl(jobs).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def load_jobs(path: Path) -> list[JobPosting]:
    jobs = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                jobs.append(JobPosting.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid posting: {exc}") from exc
    if not jobs:
        raise ValueError(f"{path}: no postings")
    if len({job.id for job in jobs}) != len(jobs):
        raise ValueError(f"{path}: duplicate posting ids")
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic job-posting dataset")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=Path("data/jobs_10k.jsonl"))
    args = parser.parse_args()
    digest = write_jobs(generate_jobs(args.count, args.seed), args.out)
    print(f"wrote {args.count} postings to {args.out} (sha256 {digest})")


if __name__ == "__main__":
    main()
