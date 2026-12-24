"""Compares the runtimes on accuracy and throughput and prints one JSON report.

Needs export_onnx.py to have run, pyarrow, and the pinned SciFact corpus, queries and qrels in the
Hugging Face cache. Each runtime runs in its own process, one after another.
"""

import argparse
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from baseline import DATASET, REVISION, corpus, measure
from models import MODELS
from runtime import RUNTIMES, load_model

QRELS, QRELS_REVISION = "BeIR/scifact-qrels", "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
SUBSET = 512  # documents also run one at a time, to show the effect of batch composition


def queries():
    import pyarrow.parquet as pq

    path = hf_hub_download(
        DATASET, "queries/queries-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
    )
    return {str(r["_id"]): r["text"] for r in pq.read_table(path).to_pylist()}


def corpus_ids():
    import pyarrow.parquet as pq

    path = hf_hub_download(
        DATASET, "corpus/corpus-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
    )
    return [str(i) for i in pq.read_table(path, columns=["_id"])["_id"].to_pylist()]


def qrels():
    path = hf_hub_download(QRELS, "test.tsv", repo_type="dataset", revision=QRELS_REVISION)
    relevant = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        query, doc, score = line.split("\t")
        if int(score) > 0:
            relevant.setdefault(query, {})[doc] = int(score)
    return relevant


def sentiment_texts():
    """Synthetic sentences with an intended polarity; no labelled sentiment set is pinned."""
    nouns = "film service battery paper lecture hotel update meal design answer".split()  # noqa: SIM905
    positive = "great excellent delightful useful brilliant pleasant reliable clear".split()  # noqa: SIM905
    negative = "terrible awful dull useless broken unpleasant flaky confusing".split()  # noqa: SIM905
    frames = [
        ("The {n} was {a}.", False),
        ("I thought the {n} was really {a}, to be honest.", False),
        ("The {n} was not {a} at all.", True),
        ("Although we expected little, this {n} turned out {a}.", False),
    ]
    texts, intended = [], []
    for (frame, negated), noun, (words, polarity) in itertools.product(
        frames, nouns, ((positive, True), (negative, False))
    ):
        for word in words:
            texts.append(frame.format(n=noun, a=word))
            intended.append("POSITIVE" if polarity != negated else "NEGATIVE")
    return texts, intended


def run_batched(model, texts, size):
    return [r for i in range(0, len(texts), size) for r in model.run(texts[i : i + size]).results]


def child(runtime, out, threads, seconds):
    """Writes one runtime's outputs and throughput to the directory."""
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    docs = corpus()
    minilm = load_model(runtime, MODELS["minilm"], threads=threads)
    sst2 = load_model(runtime, MODELS["sst2"], threads=threads)

    def vectors(texts, size):
        return np.stack([r["vector"] for r in run_batched(minilm, texts, size)])

    texts, _ = sentiment_texts()
    arrays = {
        "docs": vectors(docs, 32),
        "queries": vectors(list(queries().values()), 32),
        "docs_single": vectors(docs[:SUBSET], 1),
    }
    for size, suffix in ((32, ""), (1, "_single")):
        rows = run_batched(sst2, texts, size)
        arrays[f"labels{suffix}"] = np.array([r["label"] for r in rows])
        arrays[f"scores{suffix}"] = np.array([r["score"] for r in rows])
    np.savez(out / f"{runtime}.npz", **arrays)

    if seconds > 0:
        torch.set_num_threads(1)
        model = load_model(runtime, MODELS["minilm"], threads=1)
        speed = [measure(model, docs, size, seconds) for size in (1, 8, 32)]
        (out / f"{runtime}.json").write_text(json.dumps(speed), encoding="utf-8")


def cosines(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def spread(values):
    return {
        "min": float(values.min()),
        "p1": float(np.percentile(values, 1)),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
    }


def retrieval(docs, query_vectors, doc_ids, query_ids, relevant):
    """nDCG@10 and recall@10 by exact cosine search, averaged over the judged queries."""
    row = {q: i for i, q in enumerate(query_ids)}
    scores = query_vectors[[row[q] for q in relevant]] @ docs.T  # vectors are unit length
    discounts = 1 / np.log2(np.arange(2, 12))
    ndcg, recall = [], []
    for query, ranking in zip(relevant, np.argsort(-scores, axis=1, kind="stable")[:, :10], strict=True):
        judged = relevant[query]
        gains = np.array([judged.get(doc_ids[i], 0) for i in ranking])
        ideal = np.sort(np.array(list(judged.values())))[::-1][:10]
        ndcg.append((gains * discounts).sum() / (ideal * discounts[: len(ideal)]).sum())
        recall.append((gains > 0).sum() / len(judged))
    return {
        "ndcg@10": round(float(np.mean(ndcg)), 4),
        "recall@10": round(float(np.mean(recall)), 4),
        "queries": len(relevant),
    }


def report(outputs, speeds):
    doc_ids, query_ids, relevant = corpus_ids(), list(queries()), qrels()
    _, intended = sentiment_texts()
    torch_out = outputs.get("torch")
    result = {}
    for name, out in outputs.items():
        singles = np.concatenate([out["docs_single"], out["docs"][SUBSET:]])
        entry = {
            "minilm": {
                "retrieval": retrieval(out["docs"], out["queries"], doc_ids, query_ids, relevant),
                "batch_1_vs_32_cosine": spread(cosines(out["docs_single"], out["docs"][:SUBSET])),
                "batch_1_vs_32_max_abs_diff": float(np.abs(out["docs_single"] - out["docs"][:SUBSET]).max()),
                # The first SUBSET documents replaced by their one-at-a-time vectors.
                "retrieval_subset_single": retrieval(singles, out["queries"], doc_ids, query_ids, relevant),
            },
            "sst2": {
                "texts": len(intended),
                "intended_label_accuracy": float((out["labels"] == np.array(intended)).mean()),
                "batch_1_vs_32_label_flips": int((out["labels"] != out["labels_single"]).sum()),
                "batch_1_vs_32_max_score_diff": float(np.abs(out["scores"] - out["scores_single"]).max()),
            },
        }
        if torch_out is not None and name != "torch":
            everything = np.concatenate([out["docs"], out["queries"]])
            reference = np.concatenate([torch_out["docs"], torch_out["queries"]])
            entry["minilm"]["cosine_vs_torch"] = spread(cosines(everything, reference))
            entry["minilm"]["max_abs_diff_vs_torch"] = float(np.abs(everything - reference).max())
            entry["sst2"]["label_agreement_with_torch"] = float((out["labels"] == torch_out["labels"]).mean())
            entry["sst2"]["max_score_diff_vs_torch"] = float(
                np.abs(out["scores"] - torch_out["scores"]).max()
            )
        if name in speeds:
            entry["minilm"]["throughput_1_thread"] = speeds[name]
        result[name] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtimes", nargs="+", choices=sorted(RUNTIMES), default=list(RUNTIMES))
    parser.add_argument("--threads", type=int, default=4, help="threads for the accuracy runs")
    parser.add_argument("--seconds", type=float, default=12, help="per batch size; 0 skips throughput")
    parser.add_argument("--child", metavar="DIR", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.runtimes[0], Path(args.child), args.threads, args.seconds)
        return
    with tempfile.TemporaryDirectory() as tmp:
        outputs, speeds = {}, {}
        for name in args.runtimes:
            command = [sys.executable, __file__, "--child", tmp, "--runtimes", name]
            command += ["--threads", str(args.threads), "--seconds", str(args.seconds)]
            subprocess.run(command, check=True, stdout=sys.stderr)
            with np.load(Path(tmp) / f"{name}.npz") as data:
                outputs[name] = dict(data)
            speed = Path(tmp) / f"{name}.json"
            if speed.exists():
                speeds[name] = json.loads(speed.read_text(encoding="utf-8"))
        print(json.dumps(report(outputs, speeds), indent=2))


if __name__ == "__main__":
    main()
