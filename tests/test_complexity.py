"""Check analytical costs against all three frozen resource tables."""

import csv
from pathlib import Path
from statistics import mean
import unittest
from stp_rp.complexity import cost
from stp_rp.projections import make_projection, LABELS
from stp_rp.datasets import config, DATASETS

ROOT = Path(__file__).resolve().parents[1]
CODES = {v: k for k, v in LABELS.items()}
CONFIGS = {config(k)["dataset"]: config(k) for k in DATASETS}


def read(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def counts(cfg, r, seed, head):
    d = int(r["d"])
    op = make_projection(
        CODES[r["method"]],
        cfg["D"],
        cfg["d"] if d == cfg["D"] else d,
        int(r.get("block_length") or r.get("b") or cfg["b"]) or cfg["b"],
        cfg["classes"],
        seed,
        cfg["trp"],
    )
    return cost(op, head)


class Accounting(unittest.TestCase):
    def test_svm_replicates(self):
        fields = {
            "projection_B": "projection_storage_B",
            "total_B": "total_static_B",
            "projection_mul": "front_multiplications",
            "total_mul": "total_multiplications",
        }
        saved = read("replicates/svm")
        self.assertEqual(len(saved), 1232)
        cache = {}
        for row in saved:
            cfg = CONFIGS[row["dataset"]]
            seed = int(row["seed"]) if row["method"] == "SRP" else 0
            key = (cfg["D"], row["d"], row["method"], seed)
            if key not in cache:
                cache[key] = counts(cfg, row, seed, "SVM")
            for a, b in fields.items():
                self.assertEqual(cache[key][a], float(row[b]), (key, b))

    def test_block_grid(self):
        saved = read("BLOCK_RESOURCES")
        self.assertEqual(len(saved), 18)
        for row in saved:
            c = counts(CONFIGS[row["dataset"]], row, 0, "SVM")
            for k, v in c.items():
                self.assertEqual(v, int(row[k]), (row["dataset"], row["b"], k))

    def test_mlp_grid(self):
        saved = {r["group_id"]: r for r in read("MLP_COMPRESSION_RESULTS")}
        self.assertEqual(len(saved), 36)
        for name, row in saved.items():
            cfg = CONFIGS["Fashion-MNIST"]
            results = [counts(cfg, row, s, "MLP") for s in cfg["seeds"]]
            for field, column in (
                ("projection_B", "projection_B_mean"),
                ("total_B", "system_B_mean"),
                ("total_mul", "total_mul_mean"),
                ("total_add_sub", "total_add_mean"),
            ):
                self.assertAlmostEqual(
                    mean(r[field] for r in results), float(row[column]), places=6, msg=(name, field)
                )
