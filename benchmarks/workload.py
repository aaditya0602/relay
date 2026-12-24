"""Input texts from BeIR/SciFact and seeded arrival schedules.

Run directly to build the text cache. That needs pyarrow (worker/requirements-dev.txt); reading the cache
does not.
"""

import json
from pathlib import Path

import numpy as np

DATASET, REVISION = "BeIR/scifact", "b3b5335604bf5ee3c4447671af975ea25143d4f5"
CACHE = Path(__file__).parent / "data" / "scifact.json"


def build():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = {}
    for name in ("queries", "corpus"):
        path = hf_hub_download(
            DATASET, f"{name}/{name}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
        )
        rows = pq.read_table(path, columns=["title", "text"]).to_pylist()
        out[name] = [f"{r['title']} {r['text']}".strip() for r in rows]
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(out), encoding="utf-8")


def load():
    """Text sets by name: short queries, long documents, and an even mix of both."""
    if not CACHE.exists():
        raise SystemExit(f"{CACHE} is missing: run `python benchmarks/workload.py` with pyarrow installed")
    raw = json.loads(CACHE.read_text(encoding="utf-8"))
    queries, documents = raw["queries"], raw["corpus"]
    mixed = [t for pair in zip(queries, documents) for t in pair]
    return {"short": queries, "long": documents, "mixed": mixed}


def poisson(rng, rate, seconds):
    gaps = rng.exponential(1 / rate, int(rate * seconds * 1.5) + 50)
    times = np.cumsum(gaps)
    return times[times < seconds].tolist()


def sample(rng, texts, n):
    """n positions in texts, in random order and without repeats until all have been used."""
    rounds = [rng.permutation(len(texts)) for _ in range(n // len(texts) + 1)]
    return np.concatenate(rounds)[:n].tolist()


if __name__ == "__main__":
    build()
