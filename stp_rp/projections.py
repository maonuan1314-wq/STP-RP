"""Shared-coefficient vector STP and matched input-compression controls."""

from __future__ import annotations
import math
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn

METHODS = ("DenseT", "SRP", "TRP", "Identity", "RP", "SRHT", "STPFixed", "STPTrainable")


class CompressionModel(nn.Module):
    def __init__(self, ds_cfg, method, seed):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        if any(
            isinstance(ds_cfg[k], bool) or int(ds_cfg[k]) != ds_cfg[k]
            for k in ("D", "d", "n", "p", "q", "classes")
        ):
            raise ValueError("Dimensions must be integers")
        if isinstance(seed, bool) or int(seed) != seed:
            raise ValueError("Seed must be an integer")
        self.cfg = {k: int(ds_cfg[k]) for k in ("D", "d", "n", "p", "q", "classes")}
        self.method, self.seed = method, int(seed)
        c = self.cfg
        if not (
            c["n"] >= 1
            and c["D"] > 0
            and c["d"] > 0
            and c["D"] == c["n"] * c["p"]
            and c["d"] == c["n"] * c["q"]
            and 1 <= c["q"] < c["p"]
            and c["classes"] >= 2
        ):
            raise ValueError("Require D=np, d=nq, 1<=q<p, classes>=2")
        self.out_dim = c["D"] if method == "Identity" else c["d"]
        if method in ("RP", "DenseT"):
            w = np.random.default_rng(101 + self.seed).standard_normal(
                (c["D"], c["d"]), dtype=np.float32
            ) / math.sqrt(c["d"])
            w = torch.from_numpy(np.asarray(w, dtype=np.float32))
            if method == "DenseT":
                self.W = nn.Parameter(w)
            else:
                self.register_buffer("W", w)
        elif method == "SRP":
            rng = np.random.default_rng(self.seed)
            alpha = 1 / math.sqrt(c["D"])
            nonzero = rng.random((c["D"], c["d"])) < alpha
            negative = rng.random((c["D"], c["d"])) < 0.5
            row, col = np.nonzero(nonzero.T)
            values = np.where(negative[col, row], -1.0, 1.0).astype(np.float32) * np.float32(
                1 / math.sqrt(alpha * c["d"])
            )
            matrix = csr_matrix((values, (row, col)), shape=(c["d"], c["D"]), dtype=np.float32)
            matrix.sort_indices()
            for name in ("data", "indices", "indptr"):
                self.register_buffer("csr_" + name, torch.from_numpy(getattr(matrix, name)))
        elif method == "TRP":
            for axis, (name, size) in enumerate((("A", ds_cfg["D1"]), ("B", ds_cfg["D2"]))):
                rng = np.random.Generator(
                    np.random.PCG64(np.random.SeedSequence([0x545250, self.seed, axis]))
                )
                factor = rng.standard_normal((size, c["d"])).astype(np.float32)
                if axis == 0:
                    factor *= np.float32(1 / math.sqrt(c["d"]))
                self.register_buffer(name, torch.from_numpy(factor))
        elif method in ("STPFixed", "STPTrainable"):
            k = np.random.default_rng(307 + self.seed).standard_normal(
                (c["p"], c["q"])
            ) / math.sqrt(c["q"])
            k = torch.from_numpy(k.astype(np.float32))
            if method == "STPTrainable":
                self.K = nn.Parameter(k)
            else:
                self.register_buffer("K", k)
        elif method == "SRHT":
            N = 1 << (c["D"] - 1).bit_length()
            rng = np.random.default_rng(419 + self.seed)
            self.register_buffer(
                "signs", torch.from_numpy(rng.choice(np.array([-1, 1], dtype=np.int8), N))
            )
            self.register_buffer(
                "indices", torch.from_numpy(rng.choice(N, c["d"], replace=False).astype(np.int32))
            )
            self.N = N
        self.last_shapes = {}
        for name, tensor in self.state_dict().items():
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite model initialization: {name}")

    def scipy_csr(self):
        return csr_matrix(
            tuple(
                getattr(self, "csr_" + key).detach().cpu().numpy()
                for key in ("data", "indices", "indptr")
            ),
            shape=(self.cfg["d"], self.cfg["D"]),
            copy=False,
        )

    def forward_features(self, x):
        c = self.cfg
        if x.ndim != 2 or x.shape[1] != c["D"]:
            raise ValueError(f"Require [B,{c['D']}], got {tuple(x.shape)}")
        self.last_shapes["input"] = list(x.shape)
        if self.method == "Identity":
            z = x
        elif self.method in ("RP", "DenseT"):
            z = x @ self.W
        elif self.method == "SRP":
            if x.device.type != "cpu":
                raise ValueError("Formal SRP uses the CPU CSR projection path")
            matrix = getattr(self, "_timing_csr", None)
            if matrix is None:
                matrix = self.scipy_csr()
            z = torch.from_numpy(np.ascontiguousarray((matrix @ x.detach().numpy().T).T))
        elif self.method == "TRP":
            z = ((x.reshape(-1, self.A.shape[0], self.B.shape[0]) @ self.B) * self.A).sum(dim=1)
        elif self.method == "SRHT":
            a = torch.nn.functional.pad(x, (0, self.N - c["D"])) * self.signs
            h = 1
            while h < self.N:
                v = a.reshape(len(x), -1, 2 * h)
                u, w = v[:, :, :h], v[:, :, h:]
                a = torch.cat((u + w, u - w), dim=-1).reshape(len(x), self.N)
                h *= 2
            z = a[:, self.indices.long()] / math.sqrt(c["d"])
        else:
            blocks = x.reshape(x.shape[0], c["p"], c["n"])
            output_blocks = torch.einsum("bpn,pq->bqn", blocks, self.K)
            z = output_blocks.reshape(x.shape[0], c["n"] * c["q"])
            self.last_shapes["input_blocks"] = list(blocks.shape)
            self.last_shapes["output_blocks"] = list(output_blocks.shape)
        self.last_shapes["compressed"] = list(z.shape)
        return z

    def forward(self, x):
        return self.forward_features(x)

    def frontend_tensor_dict(self):
        return {k: v.detach() for k, v in self.state_dict().items() if not k.startswith("head.")}


LABELS = {
    "Identity": "Identity",
    "RP": "Gaussian RP",
    "SRP": "SRP",
    "SRHT": "SRHT",
    "TRP": "Gaussian TRP",
    "STPFixed": "STP-Gaussian",
    "DenseT": "Dense-T",
    "STPTrainable": "STP-Trainable",
}


def make_projection(method, D, d, b, classes, seed=0, trp=None):
    """Use the archive's n,p,q notation for block length, input blocks and output blocks."""
    if not (0 < d < D) or b < 1 or D % b or d % b:
        raise ValueError("Require 0 < d < D and a block length dividing both")
    if trp is None:
        a = max(k for k in range(1, math.isqrt(D) + 1) if D % k == 0)
        trp = (a, D // a)
    if len(trp) != 2 or trp[0] * trp[1] != D:
        raise ValueError("Expected two TRP factors with product D")
    cfg = dict(D=D, d=d, n=b, p=D // b, q=d // b, classes=classes, D1=trp[0], D2=trp[1])
    return CompressionModel(cfg, method, seed)
