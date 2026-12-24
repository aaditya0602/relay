"""Model loading and execution."""

import time
from dataclasses import dataclass

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from models import ModelSpec
from telemetry import tracer


@dataclass
class Output:
    results: list  # one dict per input, in order: {"vector"}, {"label", "score"} or {"error"}
    tokenize_ms: float = 0.0
    infer_ms: float = 0.0
    actual_tokens: int = 0
    padded_tokens: int = 0


def invalid_reason(text):
    """Why an input cannot be run, or None. Checked per item so one bad input cannot fail its batch."""
    if not isinstance(text, str):
        return "input must be a string"
    if not text.strip():
        return "input is empty"
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates survive JSON decoding but break the tokenizer
        return "input is not valid Unicode"
    return None


class TorchModel:
    """One model on torch. Another backend only needs to replace __init__ and _forward."""

    name = "torch"

    def __init__(self, spec: ModelSpec, device: str = "cpu"):
        self.spec = spec
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, use_fast=True)
        loader = AutoModel if spec.kind == "embedding" else AutoModelForSequenceClassification
        self.model = loader.from_pretrained(spec.repo, revision=spec.revision, dtype=torch.float32)
        self.model.to(device).eval()

    def _forward(self, encoded):
        """Token embeddings for embedding models, logits for classifiers."""
        with torch.inference_mode():
            out = self.model(**encoded)
        return out.last_hidden_state if self.spec.kind == "embedding" else out.logits

    def run(self, inputs: list) -> Output:
        reasons = [invalid_reason(t) for t in inputs]
        results = [
            {"error": {"code": "invalid_input", "message": r, "retryable": False}} if r else None
            for r in reasons
        ]
        valid = [i for i, r in enumerate(reasons) if r is None]
        out = Output(results)
        if not valid:
            return out

        start = time.perf_counter()
        with tracer.start_as_current_span("tokenize"):
            encoded = self.tokenizer(
                [inputs[i] for i in valid],
                padding=True,
                truncation=True,
                max_length=self.spec.max_tokens,
                return_tensors="pt",
            ).to(self.device)
        out.tokenize_ms = (time.perf_counter() - start) * 1000
        mask = encoded["attention_mask"]
        out.actual_tokens, out.padded_tokens = int(mask.sum()), mask.numel()

        start = time.perf_counter()
        with tracer.start_as_current_span("infer"), torch.inference_mode():
            hidden = self._forward(encoded)
            if self.spec.kind == "embedding":
                weights = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)
                vectors = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
                rows = [{"vector": v} for v in vectors]
            else:
                scores, best = hidden.softmax(-1).max(-1)
                labels = self.model.config.id2label
                rows = [{"label": labels[b], "score": s} for s, b in zip(scores.tolist(), best.tolist())]
        out.infer_ms = (time.perf_counter() - start) * 1000

        for i, row in zip(valid, rows):
            results[i] = row
        return out
