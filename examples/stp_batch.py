"""Run the two archived Fashion-MNIST STP + linear SVM pipelines on input rows."""

import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from stp_rp.projections import CompressionModel

ROOT = Path(__file__).resolve().parent
CFG = dict(D=784, d=392, n=28, p=28, q=14, classes=10, D1=28, D2=28)
METHODS = {"fixed": "STPFixed", "trained": "STPTrainable"}


def inputs(path):
    raw = np.load(path, allow_pickle=False)
    if not isinstance(raw, np.ndarray) or raw.dtype.kind not in "fiu":
        raise ValueError("Provide a numeric .npy array.")
    if raw.ndim == 3 and raw.shape[1:] == (28, 28):
        raw = raw.reshape(len(raw), 784)
    if raw.ndim != 2 or raw.shape[1] != 784 or not len(raw):
        raise ValueError("Expected a nonempty [N, 784] or [N, 28, 28] array.")
    if raw.dtype == np.uint8:
        return raw.astype(np.float32) / np.float32(255)
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("Use uint8 pixels or normalized inputs in [0, 1].")
    return np.ascontiguousarray(raw, dtype=np.float32)


def classify(z, arrays, key):
    # Standardize in FP32, then apply the archived FP64 one-vs-rest head.
    scaled = z.astype(np.float32, copy=True)
    scaled -= arrays[key + "_mean"]
    scaled /= arrays[key + "_scale"]
    scores = scaled.astype(np.float64) @ arrays[key + "_coef"].T
    scores += arrays[key + "_intercept"]
    labels = arrays[key + "_classes"][scores.argmax(axis=1)]
    return labels, scores


@torch.inference_mode()
def predict(x, key):
    op = CompressionModel(CFG, METHODS[key], seed=0).eval()
    with np.load(ROOT / "fashion_svm.npz", allow_pickle=False) as arrays:
        op.K.copy_(torch.from_numpy(arrays[key + "_K"]))
        z = op(torch.from_numpy(x)).numpy()
        return classify(z, arrays, key)


def run(predictor, choices):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=ROOT / "example.npy")
    parser.add_argument("--output", type=Path, help="Optional new CSV file of class indices")
    args = parser.parse_args()
    x = inputs(args.input)
    predictions = np.column_stack([predictor(x, key)[0] for key in choices])
    header = ",".join(choices)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            np.savetxt(stream, predictions, fmt="%d", delimiter=",", header=header, comments="")
    else:
        print(header)
        for row in predictions:
            print(",".join(map(str, row)))


if __name__ == "__main__":
    run(predict, ["fixed", "trained"])
