"""Compare sweep coordinates and partition keys with the frozen records."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import gzip
import json
import struct
import unittest
import wave

import numpy as np

from experiments.runner import groups
from stp_rp.datasets import config, DATASETS, CONFIG, speakers, _idx, _read_wave, har
from stp_rp.mfcc import extract
from stp_rp.projections import LABELS
from tests.test_complexity import read


class Protocol(unittest.TestCase):
    def test_plans(self):
        opts = SimpleNamespace(
            methods=None, dimensions=None, blocks=None, seeds=None, folds=None, smoke=False
        )
        for kind, filename, count in (
            ("compression", "svm", 1232),
            ("block", "block", 210),
            ("mlp", "mlp", 180),
        ):
            planned = []
            for key in DATASETS[:1] if kind == "mlp" else DATASETS:
                cfg = config(key)
                for fold, m, d, b, seeds in groups(cfg, kind, opts):
                    planned.extend((cfg["dataset"], LABELS[m], d, b, fold, s) for s in seeds)
            saved = []
            for r in read("replicates/" + filename):
                ds = r.get("dataset", "Fashion-MNIST")
                fold = int(r["fold"]) if ds == "AudioMNIST" else 0
                if ds == "AudioMNIST" and kind == "block":
                    fold -= 1
                b = int(r.get("b") or r.get("block_length") or 0)
                saved.append((ds, r["method"], int(r["d"]), b, fold, int(r["seed"])))
            self.assertEqual(len(set(planned)), count)
            self.assertCountEqual(planned, saved)

    def test_partitions(self):
        order = np.load(CONFIG / "fashion_order.npy", allow_pickle=False)
        np.testing.assert_array_equal(np.sort(order), np.arange(60000))
        held = []
        for fold in range(5):
            s = speakers(fold)
            self.assertEqual([len(s[k]) for k in ("train", "val", "test")], [36, 12, 12])
            held.extend(s["test"])
        self.assertEqual(sorted(held), list(range(1, 61)))
        ids = json.loads((CONFIG / "har_subjects.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(sum(ids.values(), [])), list(range(1, 31)))

    def test_fashion_reader(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "train-images-idx3-ubyte").write_bytes(
                struct.pack(">IIII", 2051, 1, 28, 28) + bytes([255]) * 784
            )
            (p / "train-labels-idx1-ubyte.gz").write_bytes(
                gzip.compress(struct.pack(">IIB", 2049, 1, 6))
            )
            x, y = _idx(p, "train")
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual((x.shape, x.min(), int(y[0])), ((1, 784), 1, 6))

    def test_audio_reader(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 48000, 0, "NONE", "NONE"))
                f.writeframes(bytes(48000))
            frames = extract(_read_wave(path))
            self.assertEqual(frames.shape, (50, 32))
            self.assertTrue(np.isfinite(frames).all())

    def test_har_reader(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "train"
            p.mkdir()
            np.savetxt(p / "X_train.txt", np.arange(12).reshape(3, 4))
            np.savetxt(p / "subject_train.txt", [5, 1, 6], fmt="%d")
            np.savetxt(p / "y_train.txt", [2, 3, 4], fmt="%d")
            result = har(root, False)
            self.assertEqual(set(result), {"train", "val"})
            np.testing.assert_array_equal(result["train"][1], [1, 3])
            np.testing.assert_array_equal(result["val"][1], [2])
