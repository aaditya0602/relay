"""Converts the pinned models to ONNX: model.onnx (float32) and model.int8.onnx (dynamic int8 weights).

Writes to RELAY_ONNX_DIR (default ~/.cache/relay/onnx). Needs the onnx package and the pinned torch
weights in the Hugging Face cache.
"""

import logging
import warnings

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from models import MODELS
from runtime import TorchModel, onnx_path

# Best SciFact retrieval of the four per_channel and reduce_range combinations (see evaluate_runtimes.py).
# reduce_range also keeps 16-bit intermediate sums from saturating on x86 CPUs without VNNI.
INT8 = {"per_channel": True, "reduce_range": True, "weight_type": QuantType.QInt8}


class Head(torch.nn.Module):
    """Positional inputs and a single tensor output, which is what the exporter traces."""

    def __init__(self, model, names, output):
        super().__init__()
        self.model, self.names, self.output = model, names, output

    def forward(self, *inputs):
        return getattr(self.model(**dict(zip(self.names, inputs, strict=True))), self.output)


def ensure_exported():
    """For the tests: converts whatever is missing."""
    for spec in MODELS.values():
        if not all(onnx_path(spec, name).is_file() for name in ("model.onnx", "model.int8.onnx")):
            export(spec)


def export(spec):
    model = TorchModel(spec)
    # Two different lengths, so the trace includes the padding mask.
    sample = model.tokenizer(["a", "a longer second sentence"], padding=True, return_tensors="pt")
    names = list(sample)
    output = "last_hidden_state" if spec.kind == "embedding" else "logits"
    dynamic = {name: {0: "batch", 1: "sequence"} for name in names}
    dynamic[output] = {0: "batch", 1: "sequence"} if spec.kind == "embedding" else {0: "batch"}

    path = onnx_path(spec, "model.onnx")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Head(model.model, names, output).eval(),
        tuple(sample[name] for name in names),
        path,
        input_names=names,
        output_names=[output],
        dynamic_axes=dynamic,
        opset_version=17,
        dynamo=False,  # the dynamo exporter needs onnxscript
    )
    quantize_dynamic(path, onnx_path(spec, "model.int8.onnx"), **INT8)
    for file in (path, onnx_path(spec, "model.int8.onnx")):
        print(f"{file} {file.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.ERROR)  # quantizer advice about optional pre-processing
    warnings.filterwarnings("ignore", category=DeprecationWarning)  # the legacy exporter announces itself
    for spec in MODELS.values():
        export(spec)
