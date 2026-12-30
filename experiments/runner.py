"""Common sweep runner. Plans require no data. Explicit paths enable execution."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from stp_rp import datasets, mlp_cuda
from stp_rp.metrics import write_csv, summarize
from stp_rp.projections import LABELS, make_projection
from stp_rp.training import finish, optimize


def choose(values, available, name):
    if values is None:
        return list(available)
    if len(set(values)) != len(values) or not set(values).issubset(available):
        raise ValueError(f"Choose unique {name} from {list(available)}")
    return values


def groups(cfg, kind, args):
    block = kind == "block"
    methods = choose(args.methods, ("STPFixed", "STPTrainable") if block else LABELS, "methods")
    dimensions = choose(args.dimensions, [cfg["d"]] if block else cfg["dimensions"], "dimensions")
    blocks = choose(args.blocks, cfg["blocks"] if block else [cfg["b"]], "block lengths")
    seeds = choose(args.seeds, cfg["seeds"], "seeds")
    folds = choose(args.folds, range(cfg["split_count"]), "folds")
    if args.smoke:
        folds, dimensions, blocks, seeds = (
            folds[:1],
            (dimensions[:1] if args.dimensions else [cfg["d"]]),
            blocks[:1],
            seeds[:1],
        )
    for fold in folds:
        for method in methods:
            if method == "Identity":
                # One deterministic SVM fit per split, five distinct MLP classifiers.
                yield fold, method, cfg["D"], 0, seeds if kind == "mlp" else [0]
                continue
            for d in dimensions:
                for b in blocks:
                    yield fold, method, d, b if method.startswith("STP") else 0, seeds


def arguments(kind):
    p = argparse.ArgumentParser(
        description="Print the design, run a synthetic smoke check, or fit on local data."
    )
    p.add_argument(
        "--dataset",
        choices=datasets.DATASETS if kind != "mlp" else ("fashion_mnist",),
        default="fashion_mnist",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--data-root", type=Path, help="Directory of one unpacked dataset")
    mode.add_argument(
        "--smoke", action="store_true", help="Two epochs on random arrays. No benchmark evaluation."
    )
    p.add_argument("--out", type=Path, help="New directory for this run")
    p.add_argument(
        "--include-test",
        action="store_true",
        help="Score the official test partition after fitting",
    )
    p.add_argument("--methods", nargs="+", choices=list(LABELS))
    for flag in ("dimensions", "blocks", "folds", "seeds"):
        p.add_argument("--" + flag, nargs="+", type=int)
    p.add_argument("--threads", type=int, default=4, help="LIBLINEAR threads")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    if kind == "mlp":
        p.add_argument("--engine", choices=("portable", "archived-cuda"), default="portable")
    args = p.parse_args()
    if args.include_test and not args.data_root:
        p.error("--include-test requires --data-root")
    if args.threads < 1:
        p.error("Specify at least one LIBLINEAR thread")
    if args.data_root and not args.out:
        p.error("Select a new directory with --out")
    if args.smoke:
        if getattr(args, "engine", "portable") != "portable":
            p.error("The archived engine requires the full training partition")
        args.out = args.out or Path("build") / ("smoke_" + kind + "_" + args.dataset)
        torch.set_num_threads(1)
    return args


def run(kind):
    args = arguments(kind)
    cfg = datasets.config(args.dataset)
    head = "MLP" if kind == "mlp" else "SVM"
    jobs = list(groups(cfg, kind, args))
    archived = getattr(args, "engine", "portable") == "archived-cuda"
    print(cfg["dataset"], head, len(jobs), "groups", sum(len(row[-1]) for row in jobs), "fits")
    if not args.smoke and not args.data_root:
        for f, m, d, b, seeds in jobs:
            print(f"fold={f} {m} d={d} b={b} seeds={seeds}")
        return
    if archived and args.seeds not in (None, cfg["seeds"]):
        raise ValueError("The archived CUDA Graph schedule runs all five seeds together")
    if archived or args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.smoke:
        print("Synthetic software check only. Ignore accuracy values.")
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    previous = None
    for fold, method, d, b, seeds in jobs:
        if previous != fold:
            data = (
                datasets.synthetic(cfg)
                if args.smoke
                else datasets.load(args.dataset, args.data_root, fold, args.include_test)
            )
            previous = fold
        folder = args.out / f"fold{fold}_{method}_d{d}_b{b}"
        folder.mkdir()
        print(folder, flush=True)
        if archived:
            lane = mlp_cuda.fit_group(method, d, b, *data["train"], *data["val"], folder)
        for seed in seeds:
            if archived:
                net = mlp_cuda.load_mlp(method, d, b, seed, folder)
                classifier = net.head
                del net.head
                epoch = lane[seed]["best_epoch"]
            else:
                net = make_projection(
                    method,
                    cfg["D"],
                    cfg["d"] if method == "Identity" else d,
                    b or cfg["b"],
                    cfg["classes"],
                    seed,
                    cfg["trp"],
                )
                classifier, history = optimize(
                    net,
                    data["train"],
                    data["val"],
                    head,
                    cfg["C"],
                    args.device,
                    2 if args.smoke else 100,
                )
                epoch = history[-1]["best_epoch"] if history else None
                if history:
                    write_csv(folder / f"history_{seed}.csv", history)
            bundle, stats = finish(net, head, classifier, data, cfg, args.threads)
            bundle.update(synthetic=args.smoke, fold=fold, best_epoch=epoch)
            torch.save(bundle, folder / f"model_{seed}.pt")
            row = dict(
                dataset=cfg["dataset"],
                head=head,
                method=LABELS[method],
                D=cfg["D"],
                d=d,
                b=b,
                fold=fold,
                seed=seed,
                best_epoch=epoch,
                synthetic=args.smoke,
                **stats,
            )
            write_csv(folder / f"metrics_{seed}.csv", [row])
            records.append(row)
    write_csv(args.out / "models.csv", records)
    write_csv(args.out / "summary.csv", summarize(records))
    print("Wrote", args.out)
