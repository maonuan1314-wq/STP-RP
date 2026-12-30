"""Single-thread FP32 measurement of the three Fashion-MNIST CPU scopes."""

import os

for key in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "GOTO_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
from collections import defaultdict
import gc
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from deployment.models import ROOT, label, load_models, operators
from stp_rp.datasets import load
from stp_rp.inference import makecalls
from stp_rp.metrics import write_csv
from stp_rp.projections import LABELS


@torch.inference_mode()
def run(args):
    if args.check:
        probe = np.load(ROOT / "examples/example.npy", allow_pickle=False).reshape(-1, 784)
        x = np.resize(probe, (1024, 784)).astype("f")
    else:
        x = load("fashion_mnist", args.data_root)["val"][0][:1024]
    batches = torch.from_numpy(np.ascontiguousarray(x)).split(128)
    jobs = []
    seen = set()
    for s in load_models(args.models):
        if label(s) in seen:
            raise ValueError("Duplicate bundle " + label(s))
        seen.add(label(s))
        if not args.check and (s["synthetic"] or s["d"] not in (392, 784) or s["b"] not in (0, 28)):
            raise ValueError("Use paper dimensions and benchmark-trained weights for timing")
        op, head, _ = operators(s)
        features = tuple(op(t) for t in batches)
        calls = makecalls(op, head)
        for t, z in zip(batches, features):
            if z.shape != (128, s["d"]) or z.dtype != torch.float32 or not torch.isfinite(z).all():
                raise ArithmeticError(label(s))
            torch.testing.assert_close(calls[1](z), calls[2](t))
        for scope, fn, seq in zip(
            ("projection", "classifier", "end_to_end"), calls, (batches, features, batches)
        ):
            meta = dict(head=s["head"], method=LABELS[s["method"]], seed=s["seed"], scope=scope)
            jobs.append((meta, fn, seq))
    if args.check:
        print("Checked", len(seen), "models across", len(jobs), "scopes without timing.")
        return
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    raw = []
    gc.collect()
    gc.disable()
    try:
        for repeat in range(1, 8):
            for j in rng.permutation(len(jobs)):
                meta, fn, seq = jobs[j]
                structural = meta["method"] == "Identity" and meta["scope"] == "projection"
                warmed = 0
                dt = 0
                if not structural:
                    if repeat == 1:
                        for t in range(10):
                            fn(seq[t % len(seq)])
                        warmed = 10
                    start = perf_counter_ns()
                    for x in seq:
                        fn(x)
                    dt = perf_counter_ns() - start
                raw.append(
                    dict(
                        **meta,
                        repeat=repeat,
                        batch=128,
                        inputs=1024,
                        forwards=0 if structural else len(seq),
                        warmup=warmed,
                        elapsed_ns=dt,
                    )
                )
    finally:
        gc.enable()
    per_model = defaultdict(list)
    for r in raw:
        key = tuple(r[n] for n in ("head", "method", "scope", "seed"))
        per_model[key].append(r["elapsed_ns"] / 1024 / 1000)
    groups = defaultdict(list)
    for key, times in per_model.items():
        groups[key[:3]].append(median(times))
    write_csv(args.out / "rounds.csv", raw)
    write_csv(
        args.out / "medians.csv",
        [
            dict(head=h, method=m, scope=c, models=len(v), us_per_sample=median(v))
            for (h, m, c), v in sorted(groups.items())
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data-root", type=Path, help="Fashion-MNIST IDX directory")
    mode.add_argument(
        "--check", action="store_true", help="Only exercise the three paths on synthetic inputs"
    )
    parser.add_argument(
        "--models",
        type=Path,
        nargs="+",
        help="Bundles or run directories. Default: three archived models",
    )
    parser.add_argument("--core", type=int, help="Optional logical CPU, 14 on the paper host")
    parser.add_argument("--out", type=Path, default=Path("build/cpu"))
    args = parser.parse_args()
    if args.core is not None:
        import psutil

        psutil.Process().cpu_affinity([args.core])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
