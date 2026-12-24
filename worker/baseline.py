"""Measures model throughput and latency by batch size on the SciFact corpus, without a control plane."""

import argparse
import json
import statistics
import time

import torch
from huggingface_hub import hf_hub_download

from models import MODELS
from runtime import TorchModel

DATASET, REVISION = "BeIR/scifact", "b3b5335604bf5ee3c4447671af975ea25143d4f5"


def corpus():
    import pyarrow.parquet as pq

    path = hf_hub_download(
        DATASET, "corpus/corpus-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
    )
    rows = pq.read_table(path, columns=["title", "text"]).to_pylist()
    return [f"{r['title']} {r['text']}".strip() for r in rows]


def measure(model, texts, batch_size, seconds):
    model.run(texts[:batch_size])  # warm up at this shape, not timed
    latencies, items, i = [], 0, 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        batch = [texts[(i + k) % len(texts)] for k in range(batch_size)]
        i += batch_size
        before = time.perf_counter()
        model.run(batch)
        latencies.append((time.perf_counter() - before) * 1000)
        items += batch_size
    elapsed = time.perf_counter() - start
    cuts = statistics.quantiles(latencies, n=20) if len(latencies) > 1 else latencies * 19
    return {
        "batch_size": batch_size,
        "batches": len(latencies),
        "items_per_s": round(items / elapsed, 1),
        "latency_ms_p50": round(statistics.median(latencies), 2),
        "latency_ms_p95": round(cuts[-1], 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="minilm")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=12, help="time spent on each batch size")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    texts = corpus()
    model = TorchModel(MODELS[args.model])
    results = [measure(model, texts, size, args.seconds) for size in (1, 8, 32)]
    print(
        json.dumps(
            {
                "model": args.model,
                "threads": args.threads,
                "torch": torch.__version__,
                "corpus_docs": len(texts),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
