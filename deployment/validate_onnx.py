"""Compare ONNX Runtime outputs with the FP32 PyTorch path on synthetic inputs."""

import hashlib

import numpy as np
import onnxruntime as ort
import torch

from .models import ROOT, operators


@torch.inference_mode()
def validate(payload, bundle, projection_only=False):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    sess = ort.InferenceSession(payload, cfg, providers=["CPUExecutionProvider"])
    x = np.load(ROOT / "examples/example.npy", allow_pickle=False).reshape(-1, 784)
    x = np.concatenate([x, np.random.default_rng(7).random((5, 784), dtype="f")]).astype("f")
    op, head, _ = operators(bundle)
    ref = torch.cat([op(torch.from_numpy(row[None])) for row in x])
    if not projection_only:
        ref = torch.cat([head(row[None]) for row in ref])
    expected = ref.numpy().astype("d")
    actual = np.concatenate([sess.run(None, {"input": row[None]})[0] for row in x])
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ArithmeticError("Non-finite inference output")
    diff = actual - expected
    relative = float(np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-12))
    maximum = float(np.abs(diff).max())
    if relative > 1e-4 and maximum > 1e-5:
        raise ArithmeticError(f"ONNX discrepancy: relative L2 {relative}, max abs {maximum}")
    if not projection_only:
        np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    return dict(
        sha256=hashlib.sha256(payload).hexdigest(),
        samples=len(x),
        relative_l2=relative,
        max_abs=maximum,
    )
