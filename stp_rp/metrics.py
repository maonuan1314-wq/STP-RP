"""Report percentages, with equal weights for each AudioMNIST speaker fold."""

import csv
import statistics
from collections import defaultdict
from sklearn.metrics import accuracy_score, f1_score


def evaluate(name, truth, pred):
    return {
        name + "_acc_pct": 100 * accuracy_score(truth, pred),
        name + "_macro_f1_pct": 100 * f1_score(truth, pred, average="macro", zero_division=0),
    }


def summarize(records):
    by_model = defaultdict(list)
    fields = ["dataset", "head", "method", "D", "d", "b", "synthetic"]
    for row in records:
        by_model[tuple(row[k] for k in fields)].append(row)
    for key, group in by_model.items():
        folds = sorted({r["fold"] for r in group})
        result = dict(zip(fields, key), n_models=len(group))
        for col in group[0]:
            if not col.endswith("_pct"):
                continue
            vals = [r[col] for r in group]
            if key[0] == "AudioMNIST":
                vals = [statistics.mean(r[col] for r in group if r["fold"] == f) for f in folds]
            result["n_units"] = len(vals)
            result[col] = statistics.mean(vals)
            result[col + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else None
        yield result


def write_csv(path, records):
    records = list(records)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
