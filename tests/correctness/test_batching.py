"""Batching must not change results: padded batches against one-at-a-time runs, and reference vectors.

torch and onnx (float32) are held to that. onnx-int8 computes activation scales per batch, so it is only
held to a floor that catches a broken conversion; evaluate_runtimes.py measures it properly.
"""

import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "worker"))

import numpy as np
import pytest
from export_onnx import ensure_exported
from models import MODELS
from runtime import load_model

MIN_COSINE, MAX_DIFF = 0.99999, 1e-5
# Across runtimes the kernels differ; measured 2.6e-7 on embeddings and 4.1e-6 on scores.
MAX_SCORE_DIFF_VS_TORCH = 5e-5
# int8 floors; measured minimum cosine 0.965 and label agreement 0.969 on these texts.
INT8_MIN_COSINE, INT8_MIN_AGREEMENT = 0.9, 0.9
EXACT = ["torch", "onnx"]
WORDS = (  # noqa: SIM905
    "the a system queue batch worker latency throughput is not very good bad great terrible cell protein "
    "study shows increased risk of disease in patients movie loved hated distributed lease token model"
).split()
GOLDEN = json.loads(Path(__file__).with_name("golden_minilm.json").read_text(encoding="utf-8"))


def mixed_texts():
    rng = random.Random(7)
    lengths = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 300, 400, 520, 700]  # crosses both token limits
    texts = [" ".join(rng.choices(WORDS, k=n)) + "." for n in lengths * 4]
    texts[5] = "Café naïve résumé, 東京 🚀!"
    texts[11] = "x" * 4000
    rng.shuffle(texts)
    return texts


@pytest.fixture(scope="module")
def models():
    ensure_exported()
    loaded = {}

    def get(name, runtime="torch"):
        key = runtime, name
        return loaded.get(key) or loaded.setdefault(key, load_model(runtime, MODELS[name]))

    return get


def batched(model, texts, size):
    return [r for i in range(0, len(texts), size) for r in model.run(texts[i : i + size]).results]


@pytest.fixture(scope="module")
def singles(models):
    """One-at-a-time results, computed once per model."""
    done = {}

    def get(name, runtime="torch"):
        if (name, runtime) not in done:
            done[name, runtime] = batched(models(name, runtime), mixed_texts(), 1)
        return done[name, runtime]

    return get


def assert_close(actual, expected, label):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    diff = np.abs(a - b).max()
    print(f"{label}: min cosine {cosine.min():.9f}, max abs diff {diff:.3e}")
    assert cosine.min() >= MIN_COSINE and diff <= MAX_DIFF


@pytest.mark.parametrize("runtime", EXACT)
@pytest.mark.parametrize("size", [8, 32, 64])
def test_embeddings_do_not_depend_on_batching(models, singles, size, runtime):
    model, texts = models("minilm", runtime), mixed_texts()
    single = [r["vector"] for r in singles("minilm", runtime)]
    actual = [r["vector"] for r in batched(model, texts, size)]
    assert_close(actual, single, f"{runtime} minilm batch {size}")


def assert_same_labels(actual, expected, max_diff, label):
    assert [r["label"] for r in actual] == [r["label"] for r in expected]
    diff = max(abs(a["score"] - b["score"]) for a, b in zip(actual, expected, strict=True))
    print(f"{label}: max score diff {diff:.3e}")
    assert diff <= max_diff


@pytest.mark.parametrize("runtime", EXACT)
@pytest.mark.parametrize("size", [8, 32, 64])
def test_classification_does_not_depend_on_batching(models, singles, size, runtime):
    grouped = batched(models("sst2", runtime), mixed_texts(), size)
    assert_same_labels(grouped, singles("sst2", runtime), 1e-5, f"{runtime} sst2 batch {size}")


def test_onnx_embeddings_match_torch(models, singles):
    actual = [r["vector"] for r in batched(models("minilm", "onnx"), mixed_texts(), 32)]
    assert_close(actual, [r["vector"] for r in singles("minilm")], "onnx against torch, minilm")


def test_onnx_scores_match_torch(models, singles):
    actual = batched(models("sst2", "onnx"), mixed_texts(), 32)
    assert_same_labels(actual, singles("sst2"), MAX_SCORE_DIFF_VS_TORCH, "onnx against torch, sst2")


@pytest.mark.parametrize("size", [1, 32])
def test_int8_stays_near_torch(models, singles, size):
    texts = mixed_texts()
    vectors = [r["vector"] for r in batched(models("minilm", "onnx-int8"), texts, size)]
    reference = [r["vector"] for r in singles("minilm")]
    cosine = (np.asarray(vectors) * np.asarray(reference)).sum(1)
    labels = [r["label"] for r in batched(models("sst2", "onnx-int8"), texts, size)]
    agreement = np.mean([a == b["label"] for a, b in zip(labels, singles("sst2"), strict=True)])
    print(
        f"int8 batch {size}: min cosine {cosine.min():.5f}, mean {cosine.mean():.5f}, labels {agreement:.3f}"
    )
    assert cosine.min() >= INT8_MIN_COSINE and agreement >= INT8_MIN_AGREEMENT


@pytest.mark.parametrize("runtime", EXACT)
@pytest.mark.parametrize("size", [1, 5])
def test_embeddings_match_sentence_transformers(models, size, runtime):
    model = models("minilm", runtime)
    assert GOLDEN["revision"] == model.spec.revision
    actual = [r["vector"] for r in batched(model, GOLDEN["texts"], size)]
    assert_close(actual, GOLDEN["embeddings"], f"{runtime} golden batch {size}")
