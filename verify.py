"""Rebuild numeric Tables 2-5 from saved results, without network or ML dependencies."""

import csv
import hashlib
import math
import statistics as st
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "build"
OUT.mkdir(exist_ok=True)
if not __debug__:
    raise RuntimeError("Run without -O so checks remain enabled.")
if (ROOT / "SHA256SUMS").exists():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    print("File hashes OK")


def read(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def groups(name, fields):
    result = defaultdict(list)
    for row in read(name):
        result[tuple(row[k] for k in fields.split())].append(row)
    return result


def check(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-7, rel_tol=1e-10), (a, b)


def write(n, fields, records):
    with (OUT / f"table{n}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(records)


def fmt(x, digits=2):
    return f"{Decimal(str(x)).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP):.{digits}f}"


def summary_check(summary, records, fields):
    key = lambda r: tuple(r[k] for k in fields.split())
    index = groups(records, fields)
    table = {key(r): r for r in read(summary)}
    assert table.keys() == index.keys()
    for k, batch in index.items():
        row = table[k]
        audio = row["dataset"] == "AudioMNIST"
        n = 1 if row["method"] == "Identity" else 5
        assert len(batch) == len({(r["fold"], r["seed"]) for r in batch}) == n * (5 if audio else 1)
        assert len(batch) == int(row["n_models"])
        for metric in ("test_acc_pct", "test_macro_f1_pct"):
            unit = defaultdict(list)
            for r in batch:
                unit[r["fold" if audio else "seed"]].append(float(r[metric]))
            means = list(map(st.mean, unit.values()))
            assert len(means) == int(row["n_units"])
            check(st.mean(means), row[metric])
            if len(means) > 1:
                check(st.stdev(means), row[metric + "_sd"])
    return table


svm = summary_check("MAIN_RESULTS", "replicates/svm", "dataset method d")
block = summary_check("BLOCK_SUMMARY", "replicates/block", "dataset method d b")
assert (len(svm), len(block)) == (108, 18)
for r in read("SVM_COMPRESSION_RESULTS"):
    s = svm[r["dataset"], r["method"], r["d"]]
    for k in ("test_acc_pct", "total_static_KiB", "total_multiplications"):
        check(r[k], s[k])
mlp = groups("replicates/mlp", "group_id")
assert len(mlp) == 36
for r in read("MLP_COMPRESSION_RESULTS") + read("MLP_MAIN_RESULTS"):
    runs = mlp[r["group_id"],]
    assert len(runs) == len({v["seed"] for v in runs}) == 5
    for key in ("test_acc", "test_macro_f1"):
        v = [float(x[key]) for x in runs]
        check(st.mean(v), r[key + "_mean"])
        check(st.stdev(v), r[key + "_sd"])
print("Accuracy and macro-F1 checked for 108 SVM, 18 block and 36 MLP groups")

timing = defaultdict(lambda: defaultdict(list))
for r in read("CPU_B128_rounds") + read("replicates/cpu_identity"):
    assert int(r["batch"]) == 128
    timing[r["head"], r["method"], r["scope"]][r["seed"]].append(
        float(r["elapsed_ns"]) / int(r["inputs"]) / 1000
    )
assert len(timing) == 48
for r in read("CPU_B128_SUMMARY"):
    if r["batch"] != "128":
        continue
    seeds = timing[r["head"], r["method"], r["scope"]]
    assert seeds and all(len(a) == 7 for a in seeds.values())
    check(st.median(map(st.median, seeds.values())), 1000 * float(r["ms_sample_median"]))
boards = {}
keyboard = lambda r: (r["head"], r["method"], r["board"])
models = {keyboard(r): r["sha256"] for r in read("replicates/board_models")}
for r in read("STM32_RESULTS") + read("STM32_deployment"):
    key = keyboard(r)
    if key in boards:
        assert models[key] == boards[key]["sha256"]
        for k in ("cycles", "latency_ms", "compiled_flash_B"):
            check(boards[key][k], r[k])
    else:
        boards[key] = r
assert len(boards) == 38
print("48 CPU groups and 38 distinct board measurements checked for coverage and consistency")

cfg = read("dataset_config")
cols = "dataset classes train validation test D d b svm_C"
write(2, cols, [[r[k] for k in cols.split()] for r in cfg])
methods = [
    "Identity",
    "Gaussian RP",
    "SRP",
    "SRHT",
    "Gaussian TRP",
    "STP-Gaussian",
    "Dense-T",
    "STP-Trainable",
]
main, resources = [], []
for c in cfg:
    ds = c["dataset"]
    for m in methods:
        s = svm[ds, m, c["D" if m == "Identity" else "d"]]
        main.append(
            [
                ds,
                m,
                fmt(s["test_acc_pct"]),
                "---" if m == "Identity" else fmt(s["projection_storage_KiB"]),
                fmt(s["total_static_KiB"]),
                fmt(s["total_multiplications"], int(m == "SRP")),
            ]
        )
    for r in read("BLOCK_RESOURCES"):
        if r["dataset"] == ds and r["method"] == "STP-Gaussian":
            resources.append(
                [
                    ds,
                    r["b"],
                    fmt(int(r["projection_B"]) / 1024),
                    fmt(int(r["total_B"]) / 1024),
                    r["projection_mul"],
                ]
            )
write(3, "dataset method accuracy_pct projection_KiB model_KiB multiplications", main)
write(4, "dataset b projection_KiB model_KiB projection_multiplications", resources)
write(
    5,
    "scope method STM32H7S78-DK_cycles NUCLEO-H743ZI2_cycles",
    [
        [h, m, boards[h, m, "STM32H7S78-DK"]["cycles"], boards[h, m, "NUCLEO-H743ZI2"]["cycles"]]
        for h in ("Projection", "SVM")
        for m in methods
        if (h, m) != ("Projection", "Identity")
    ],
)
print("Wrote Tables 2-5 in build/")
