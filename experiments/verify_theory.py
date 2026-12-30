"""Controlled rank experiment for the first two propositions. No dataset needed."""

import argparse
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stp_rp.theory import controlled, spectrum, stream


def ratios(draws=12000):
    x, q, e = controlled()
    rh = np.empty((len(e), draws))
    products = np.empty(draws)
    distances = np.empty(draws)
    for a in range(0, draws, 128):
        z = min(draws, a + 128)
        k = np.stack(
            [stream((1, 1, t)).standard_normal((28, 14)) / math.sqrt(14) for t in range(a, z)]
        )
        y = k.swapaxes(-2, -1)[None, :, :, :] @ x[:, None, :, :]
        rh[:, a:z] = np.sum(np.square(y), axis=(2, 3)) / q[:, None]
        products[a:z] = (y[0] * y[-1]).sum((1, 2))
        distances[a:z] = np.square(y[0] - y[-1]).sum((1, 2))
    return e, rh, products, distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=12000)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("At least two independent draws are required")
    x, _, _ = controlled()
    e, rh, products, distances = ratios(args.draws)
    delta = x[0] - x[-1]
    print("Inner product, observed / expected", products.mean(), np.sum(x[0] * x[-1]))
    print("Squared distance, observed / expected", distances.mean(), np.sum(delta**2))
    print("Effective rank of the difference", spectrum(delta[None])[1][0])
    print("E(X)     mean R     var R       2/(s E)    var ratio to dense")
    for h, r in zip(e, rh):
        print(
            f"{h:4.0f}    {r.mean():.6f}   {r.var(ddof=1):.6f}    {2 / (14 * h):.6f}   {28 / h:.4f}"
        )


if __name__ == "__main__":
    main()
