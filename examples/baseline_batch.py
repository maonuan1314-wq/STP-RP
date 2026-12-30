"""Run the matching uncompressed Fashion-MNIST linear SVM baseline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from examples.stp_batch import ROOT, classify, run


def baseline(x, key="identity"):
    with np.load(ROOT / "fashion_svm.npz", allow_pickle=False) as arrays:
        return classify(x, arrays, key)


if __name__ == "__main__":
    run(baseline, ["identity"])
