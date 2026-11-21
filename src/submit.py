"""Writing and describing submission files."""

import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from datasets import Dataset
from onnx import TensorProto, helper, numpy_helper

from src.official import Ridge, embed, export_onnx

SIZE_CAP = 20 * 2**20


def store_weights_as_fp16(path, min_values=256):
    """Halve the file: keep large weight tensors in float16 and cast them back to float32 when the model loads.

    The computation stays in float32; only the stored weights are rounded (relative error about 5e-4).
    """
    model = onnx.load(str(path))
    casts = []
    for i, init in enumerate(model.graph.initializer):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < min_values:
            continue
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16")
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        model.graph.initializer[i].CopyFrom(half)
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def write_onnx(model, path, fp16=False):
    """Export `model` in the submission format. Returns the file size in bytes."""
    export_onnx(model, str(path))
    if fp16:
        store_weights_as_fp16(path)
    return Path(path).stat().st_size


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def per_class_accuracy(onnx_path, data):
    """Leave-one-out accuracy of the official probe, split by true class: {class id: accuracy}."""
    ds = Dataset.from_parquet(str(data))
    ds = ds.select(np.flatnonzero(np.asarray(ds["label"]) != -1))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    z, y = embed(session, ds), np.asarray(ds["label"])
    correct = Ridge().fit(z, y).loo_pred == y
    return {int(c): round(float(correct[y == c].mean()), 4) for c in np.unique(y)}
