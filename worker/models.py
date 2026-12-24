"""Model registry. Run as a script to download every model at its pinned revision."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    kind: str  # embedding or classification
    max_tokens: int


MODELS = {
    s.name: s
    for s in (
        ModelSpec(
            "minilm",
            "sentence-transformers/all-MiniLM-L6-v2",
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "embedding",
            256,
        ),
        ModelSpec(
            "sst2",
            "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            "714eb0fa89d2f80546fda750413ed43d93601a13",
            "classification",
            512,
        ),
    )
}

if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    for spec in MODELS.values():
        # Only what the torch runtime reads; the repositories also carry several other weight formats.
        snapshot_download(
            spec.repo, revision=spec.revision, allow_patterns=["*.json", "*.txt", "model.safetensors"]
        )
