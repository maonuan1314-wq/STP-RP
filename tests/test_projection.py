import unittest
import numpy as np
import torch

from stp_rp import METHODS, make_projection
from stp_rp.projections import LABELS
from stp_rp.inference import project
from experiments.verify_theory import ratios


class Projection(unittest.TestCase):
    def test_block_product_and_gradient(self):
        x = torch.arange(48, dtype=torch.float32).reshape(4, 12)
        net = make_projection("STPTrainable", 12, 8, 4, 3)
        z = net(x)
        ref = x @ torch.kron(net.K, torch.eye(4))
        torch.testing.assert_close(z, ref)
        z.sum().backward()
        self.assertTrue(torch.isfinite(net.K.grad).all())

    def test_inference_matches_training(self):
        x = torch.linspace(0, 1, 3 * 784).reshape(3, 784)
        for method in METHODS:
            net = make_projection(method, 784, 392, 28, 10)
            f = project(
                "Fashion-MNIST", LABELS[method], net.frontend_tensor_dict(), net.out_dim, 28
            )
            torch.testing.assert_close(net(x), f(x), msg=method)

    def test_invalid_partition(self):
        with self.assertRaises(ValueError):
            make_projection("STPFixed", 12, 7, 4, 3)

    def test_controlled_ranks(self):
        e, r, products, distances = ratios(12000)
        np.testing.assert_allclose(e, [1, 2, 4, 7, 14, 21, 28], rtol=1e-12)
        np.testing.assert_allclose(r.mean(1), 1, atol=0.012)
        np.testing.assert_allclose(r.var(1, ddof=1), 2 / (14 * e), rtol=0.05)
        np.testing.assert_allclose(products.mean(), 1 / np.sqrt(28), atol=0.003)
        np.testing.assert_allclose(distances.mean(), 2 - 2 / np.sqrt(28), atol=0.015)
