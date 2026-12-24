"""Batching must not change results: padded batches against one-at-a-time runs, and reference vectors."""

import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "worker"))

import numpy as np
import pytest
from models import MODELS
from runtime import TorchModel

MIN_COSINE, MAX_DIFF = 0.99999, 1e-5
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
    loaded = {}
    return lambda name: loaded.get(name) or loaded.setdefault(name, TorchModel(MODELS[name]))


def batched(model, texts, size):
    return [r for i in range(0, len(texts), size) for r in model.run(texts[i : i + size]).results]


@pytest.fixture(scope="module")
def singles(models):
    """One-at-a-time results, computed once per model."""
    done = {}

    def get(name):
        if name not in done:
            done[name] = batched(models(name), mixed_texts(), 1)
        return done[name]

    return get


def assert_close(actual, expected, label):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    diff = np.abs(a - b).max()
    print(f"{label}: min cosine {cosine.min():.9f}, max abs diff {diff:.3e}")
    assert cosine.min() >= MIN_COSINE and diff <= MAX_DIFF


@pytest.mark.parametrize("size", [8, 32, 64])
def test_embeddings_do_not_depend_on_batching(models, singles, size):
    model, texts = models("minilm"), mixed_texts()
    single = [r["vector"] for r in singles("minilm")]
    assert_close([r["vector"] for r in batched(model, texts, size)], single, f"minilm batch {size}")


@pytest.mark.parametrize("size", [8, 32, 64])
def test_classification_does_not_depend_on_batching(models, singles, size):
    model, texts = models("sst2"), mixed_texts()
    single, grouped = singles("sst2"), batched(model, texts, size)
    assert [r["label"] for r in grouped] == [r["label"] for r in single]
    diff = max(abs(a["score"] - b["score"]) for a, b in zip(grouped, single, strict=True))
    print(f"sst2 batch {size}: max score diff {diff:.3e}")
    assert diff <= 1e-5


@pytest.mark.parametrize("size", [1, 5])
def test_embeddings_match_sentence_transformers(models, size):
    model = models("minilm")
    assert GOLDEN["revision"] == model.spec.revision
    actual = [r["vector"] for r in batched(model, GOLDEN["texts"], size)]
    assert_close(actual, GOLDEN["embeddings"], f"golden batch {size}")
