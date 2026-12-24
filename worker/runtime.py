"""Model loading and execution."""

import os
import time
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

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
    """One model on torch. Another backend only needs to replace _load and _forward."""

    name = "torch"

    def __init__(self, spec: ModelSpec, device: str = "cpu"):
        self.spec = spec
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, use_fast=True)
        self._load()

    def _load(self):
        loader = AutoModel if self.spec.kind == "embedding" else AutoModelForSequenceClassification
        self.model = loader.from_pretrained(self.spec.repo, revision=self.spec.revision, dtype=torch.float32)
        self.model.to(self.device).eval()
        self.labels = self.model.config.id2label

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
                rows = [{"label": self.labels[b], "score": s} for s, b in zip(scores.tolist(), best.tolist())]
        out.infer_ms = (time.perf_counter() - start) * 1000

        for i, row in zip(valid, rows):
            results[i] = row
        return out


def onnx_path(spec: ModelSpec, filename: str) -> Path:
    """Where export_onnx.py puts a model. The revision is in the path so a new pin cannot load old files."""
    root = os.environ.get("RELAY_ONNX_DIR") or Path.home() / ".cache" / "relay" / "onnx"
    return Path(root) / spec.name / spec.revision / filename


class OnnxModel(TorchModel):
    """The same model on ONNX Runtime, CPU only. Tokenizing and post-processing stay shared."""

    name = "onnx"
    filename = "model.onnx"

    def __init__(self, spec: ModelSpec, threads: int = 1):
        self.threads = threads
        super().__init__(spec)

    def _load(self):
        path = onnx_path(self.spec, self.filename)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; create it with export_onnx.py")
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Idle pool threads otherwise busy-wait after each run, using CPU that other replicas need.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        if self.spec.kind == "classification":
            self.labels = AutoConfig.from_pretrained(self.spec.repo, revision=self.spec.revision).id2label

    def _forward(self, encoded):
        feed = {name: encoded[name].numpy() for name in self.input_names}
        return torch.from_numpy(self.session.run(None, feed)[0])


class OnnxInt8Model(OnnxModel):
    name = "onnx-int8"
    filename = "model.int8.onnx"


RUNTIMES = {cls.name: cls for cls in (TorchModel, OnnxModel, OnnxInt8Model)}


def load_model(runtime: str, spec: ModelSpec, device: str = "cpu", threads: int = 1) -> TorchModel:
    if runtime == "torch":
        return TorchModel(spec, device)  # torch takes its thread count process-wide
    return RUNTIMES[runtime](spec, threads)
