import importlib.util
import unittest
import numpy as np
import torch
from deployment.models import demos, operators, ROOT
from deployment.bn_folding import fold, folded
from stp_rp.classifiers import make_mlp, fit_linear, decision
from stp_rp import mlp_cuda
from tests.test_complexity import read
from stp_rp.projections import LABELS


class Equivalence(unittest.TestCase):
    def test_bn(self):
        net = make_mlp(392, 0)
        x = torch.rand(32, 392)
        net(x)
        net.eval()
        torch.testing.assert_close(net(x), folded(x, fold(net)), rtol=1e-5, atol=2e-6)

    @torch.inference_mode()
    def test_mlp_lanes(self):
        x = torch.rand(10, 784)
        for method in LABELS:
            nets = [mlp_cuda._model(method, 392, 28, s).eval() for s in range(5)]
            group = mlp_cuda._Parallel(nets).eval()
            inp = torch.stack(
                [net.forward_features(x) if method in mlp_cuda.CACHED else x for net in nets]
            )
            torch.testing.assert_close(
                group(inp), torch.stack([n(x) for n in nets]), atol=1e-5, rtol=1e-5
            )

    def test_examples(self):
        x = torch.from_numpy(
            np.load(ROOT / "examples/example.npy", allow_pickle=False).reshape(-1, 784)
        )
        for s, expected in zip(demos(), ([4, 4, 8], [6, 4, 8], [6, 4, 8])):
            op, head, _ = operators(s)
            self.assertEqual(head(op(x)).argmax(1).tolist(), expected)
            params = {k: v.numpy() for k, v in s["weights"].items()}
            self.assertEqual(decision(op(x).numpy(), params)[0].tolist(), expected)

    def test_native_permutation(self):
        x = np.eye(3, dtype="f")[[2, 0, 1, 2, 0, 1]]
        y = np.array([2, 0, 1, 2, 0, 1])
        h = fit_linear(x, y, 0.1, threads=1)
        np.testing.assert_array_equal(decision(x, h)[0], y)

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "Install requirements-deployment.txt for ONNX verification",
    )
    def test_board_hashes(self):
        from deployment.export import build
        from deployment.validate_onnx import validate

        lookup = {
            (r["head"], r["method"]): r["sha256"]
            for f in ("STM32_RESULTS", "replicates/board_models")
            for r in read(f)
        }
        for s in demos():
            for only in [False, True] if s["method"] != "Identity" else [False]:
                report = validate(build(s, only), s, only)
                key = ("Projection" if only else "SVM", LABELS[s["method"]])
                self.assertEqual(report["sha256"], lookup[key], key)
