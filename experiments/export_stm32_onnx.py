"""Export and check FP32 graphs locally. This script never submits a board job."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from deployment.export import build
from deployment.models import label, load_models
from deployment.validate_onnx import validate
from stp_rp.metrics import write_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        type=Path,
        nargs="+",
        help="Bundles or run directories. Default: three archived SVM examples",
    )
    p.add_argument("--out", type=Path, default=Path("build/onnx"))
    p.add_argument(
        "--projections", action="store_true", help="Also export each non-identity front end alone"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for s in load_models(args.models):
        for only in [False, True] if args.projections and s["method"] != "Identity" else [False]:
            name = label(s) + ("_projection" if only else "") + ".onnx"
            payload = build(s, only)
            report = validate(payload, s, only)
            with (args.out / name).open("xb") as f:
                f.write(payload)
            rows.append(dict(file=name, seed=s["seed"], synthetic=s["synthetic"], **report))
            print(name, report["sha256"], "relative L2", report["relative_l2"])
    write_csv(args.out / "validation.csv", rows)


if __name__ == "__main__":
    main()
