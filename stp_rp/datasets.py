"""Load the upstream benchmark files using the paper's original partition keys."""

import csv
import gzip
import json
from pathlib import Path
import struct
import wave

import numpy as np
import yaml

from .mfcc import extract

CONFIG = Path(__file__).resolve().parents[1] / "configs"
DATASETS = ("fashion_mnist", "audio_mnist", "uci_har")


def config(key):
    if key not in DATASETS:
        raise ValueError(key)
    return yaml.safe_load((CONFIG / f"{key}.yaml").read_text(encoding="utf-8"))


def _idx(folder, prefix):
    def read(name, magic):
        path = folder / f"{prefix}-{name}"
        if path.exists():
            data = path.read_bytes()
        else:
            with gzip.open(str(path) + ".gz", "rb") as f:
                data = f.read()
        kind, n = struct.unpack_from(">II", data)
        if kind != magic or (magic == 2051 and struct.unpack_from(">II", data, 8) != (28, 28)):
            raise ValueError(f"Unexpected IDX header in {path}")
        return np.frombuffer(data, np.uint8, offset=16 if magic == 2051 else 8).reshape(n, -1)

    x = read("images-idx3-ubyte", 2051).astype("f") / 255
    y = read("labels-idx1-ubyte", 2049).astype("i8").reshape(-1)
    if x.shape != (len(y), 784):
        raise ValueError(prefix)
    return x, y


def fashion(root, include_test):
    order = np.load(CONFIG / "fashion_order.npy", allow_pickle=False).astype("i8")
    np.testing.assert_array_equal(np.sort(order), np.arange(60000))
    x, y = _idx(root, "train")
    pairs = {
        "train": (x[order[:54000]], y[order[:54000]]),
        "val": (x[order[54000:]], y[order[54000:]]),
    }
    if include_test:
        pairs["test"] = _idx(root, "t10k")
    return pairs


def har(root, include_test):
    keys = json.loads((CONFIG / "har_subjects.json").read_text(encoding="utf-8"))

    def source(part):
        def read(prefix, dtype):
            return np.loadtxt(root / part / f"{prefix}_{part}.txt", dtype=dtype)

        return read("X", "f"), read("y", "i8") - 1, read("subject", "i8")

    x, y, ids = source("train")
    result = {}
    for part in ("train", "val"):
        keep = np.isin(ids, keys[part.upper()])
        result[part] = x[keep], y[keep]
    if include_test:
        x, y, ids = source("test")
        if set(ids) != set(keys["TEST"]):
            raise ValueError("Unexpected UCI HAR test subjects")
        result["test"] = x, y
    return result


def speakers(fold):
    with (CONFIG / "audio_folds.csv").open(encoding="utf-8-sig", newline="") as f:
        parts = {
            r["partition"].lower(): sorted(map(int, r["speakers"].split()))
            for r in csv.DictReader(f)
            if int(r["fold"]) == fold
        }
    if sorted(sum(parts.values(), [])) != list(range(1, 61)):
        raise ValueError(f"Invalid speaker fold {fold}")
    return parts


def _read_wave(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 48000):
            raise ValueError(f"Expected 48 kHz mono PCM16 in {path}")
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768


def audio(root, fold, include_test):
    parts = speakers(fold)
    sums, sqs, n = np.zeros(32), np.zeros(32), 0
    result = {}
    for part in ("train", "val", "test") if include_test else ("train", "val"):
        count = 500 * len(parts[part])
        x = np.zeros((count, 100, 32), "f")
        y, valid = np.empty(count, "i8"), np.empty(count, "i4")
        i = 0
        for s in parts[part]:
            for name in sorted(f"{k}_{s:02d}_{j}.wav" for k in range(10) for j in range(50)):
                frames = extract(_read_wave(root / "data" / f"{s:02d}" / name))
                end = len(frames)
                x[i, :end], y[i], valid[i] = frames, int(name[0]), end
                if part == "train":
                    aa = frames.astype("d")
                    sums += aa.sum(axis=0)
                    sqs += (aa**2).sum(axis=0)
                    n += end
                i += 1
        if part == "train":
            mu = sums / n
            sc = np.sqrt(np.maximum(sqs / n - mu**2, 1e-12))
        for i, end in enumerate(valid):
            x[i, :end] = (x[i, :end] - mu) / sc
        result[part] = x.reshape(count, -1), y
    return result


def load(key, root, fold=0, include_test=False):
    cfg = config(key)
    if fold not in range(cfg["split_count"]):
        raise ValueError(f"Unknown fold {fold} for {key}")
    path = Path(root)
    if key == "fashion_mnist":
        data = fashion(path, include_test)
    elif key == "uci_har":
        data = har(path, include_test)
    else:
        data = audio(path, fold, include_test)
    for name, (x, y) in data.items():
        n = cfg["validation" if name == "val" else name]
        if (
            x.shape != (n, cfg["D"])
            or y.shape != (n,)
            or not np.isfinite(x).all()
            or set(y) != set(range(cfg["classes"]))
        ):
            raise ValueError(f"Unexpected {key} {name} features or labels")
    return data


def synthetic(cfg):
    """Small deterministic interface fixture with no benchmark data."""
    rng = np.random.default_rng(42)
    return {
        k: (rng.random((n, cfg["D"]), dtype=np.float32), np.arange(n, dtype="i8") % cfg["classes"])
        for k, n in (("train", 48), ("val", 20))
    }
