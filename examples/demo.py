"""Compare three archived models and check the projection kernels on synthetic inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from examples.baseline_batch import baseline
from examples.make_example import make_example
from examples.stp_batch import CFG, ROOT, inputs, predict
from stp_rp.projections import CompressionModel, METHODS


def main():
    x = inputs(ROOT / "example.npy")
    np.testing.assert_array_equal(x, make_example())
    print("Synthetic inputs: vertical stripes, disk, gradient")
    print("Outputs are class indices for a software check, not accuracy estimates.")
    print("Identity     ", baseline(x)[0].tolist())
    for key, label in [("fixed", "STP-Gaussian"), ("trained", "STP-Trainable")]:
        print(f"{label:13s}", predict(x, key)[0].tolist())

    with torch.inference_mode():
        tensor = torch.from_numpy(x)
        for method in METHODS:
            op = CompressionModel(CFG, method, seed=0).eval()
            y = op(tensor)
            if y.shape != (len(x), op.out_dim) or not torch.isfinite(y).all():
                raise ValueError(method)
            if method in ("STPFixed", "STPTrainable"):
                reference = (op.K.T @ tensor.reshape(-1, 28, 28)).reshape(len(x), 392)
                torch.testing.assert_close(y, reference, atol=1e-5, rtol=1e-5)
    print(f"Checked {len(METHODS)} operators and both STP contractions.")


if __name__ == "__main__":
    main()
