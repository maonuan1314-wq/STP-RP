"""Turn portable Fashion-MNIST bundles into FP32 CPU inference functions."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from stp_rp.classifiers import make_mlp
from stp_rp.inference import project
from stp_rp.projections import LABELS
from .bn_folding import fold, folded

ROOT = Path(__file__).resolve().parents[1]


def demos():
    with np.load(ROOT / "examples/fashion_svm.npz", allow_pickle=False) as arrays:
        for prefix, method in (
            ("identity", "Identity"),
            ("fixed", "STPFixed"),
            ("trained", "STPTrainable"),
        ):
            s = {
                k: torch.from_numpy(arrays[prefix + "_" + k])
                for k in ("mean", "scale", "coef", "intercept", "classes")
            }
            front = {} if prefix == "identity" else {"K": torch.from_numpy(arrays[prefix + "_K"])}
            yield dict(
                dataset="Fashion-MNIST",
                D=784,
                d=392 if front else 784,
                b=28 if front else 0,
                method=method,
                head="SVM",
                seed=0,
                front=front,
                weights=s,
                synthetic=False,
            )


def load_models(paths):
    if not paths:
        yield from demos()
        return
    for path in paths:
        files = sorted(path.rglob("model_*.pt")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No model bundles under {path}")
        for file in files:
            bundle = torch.load(file, map_location="cpu", weights_only=True)
            if bundle["dataset"] != "Fashion-MNIST" or bundle["D"] != 784:
                raise ValueError(f"Only Fashion-MNIST bundles are supported: {file}")
            yield bundle


def label(bundle):
    s = bundle
    return f"{s['head']}_{s['method']}_d{s['d']}_b{s['b']}_s{s['seed']}"


def operators(bundle):
    s = bundle
    op = project(s["dataset"], LABELS[s["method"]], s["front"], s["d"], s["b"])
    if s["head"] == "SVM":
        weights = s["weights"]
        if weights["classes"].tolist() != list(range(10)):
            raise ValueError("Expected ordered classes 0 through 9")
        w = {k: weights[k].float().contiguous() for k in ("mean", "scale", "coef", "intercept")}

        def head(z):
            return F.linear((z - w["mean"]) / w["scale"], w["coef"], w["intercept"])
    elif s["head"] == "MLP":
        net = make_mlp(s["d"], s["seed"])
        net.load_state_dict(s["weights"])
        w = fold(net.eval())

        def head(z):
            return folded(z, w)
    else:
        raise ValueError(s["head"])
    return op, head, w
