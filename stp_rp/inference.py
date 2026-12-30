"""Projection, classifier and end-to-end CPU call boundaries."""

import math
import numpy as np
import torch
from scipy.sparse import csr_matrix


def dims(ds):
    if ds != "Fashion-MNIST":
        raise ValueError(ds)
    return 784, 392, 28


def project(ds, m, s, d=None, b=None, device="cpu"):
    D, dd, bb = dims(ds)
    d = d or dd
    b = b or bb
    s = {k: v.to(device) for k, v in s.items()}
    if m == "Identity":
        return lambda x: x
    if m in ("Gaussian RP", "Dense-T"):
        return lambda x: x @ s["W"]
    if m in ("STP-Gaussian", "STP-Trainable"):
        return lambda x: torch.einsum("bpn,pq->bqn", x.reshape(-1, D // b, b), s["K"]).reshape(
            -1, d
        )
    if m == "Gaussian TRP":
        return lambda x: ((x.reshape(-1, s["A"].shape[0], s["B"].shape[0]) @ s["B"]) * s["A"]).sum(
            1
        )
    if m == "SRP":
        csr = csr_matrix(
            tuple(s["csr_" + k].numpy() for k in ("data", "indices", "indptr")), shape=(d, D)
        )
        return lambda x: torch.from_numpy(np.ascontiguousarray((csr @ x.numpy().T).T))
    if m == "SRHT":
        signs = s["signs"]
        indices = s["indices"].long()
        N = len(signs)

        def srht(x):
            a = torch.nn.functional.pad(x, (0, N - D)) * signs
            h = 1
            while h < N:
                v = a.reshape(len(x), -1, 2 * h)
                u, w = v[:, :, :h], v[:, :, h:]
                a = torch.cat((u + w, u - w), dim=-1).reshape(len(x), N)
                h *= 2
            return a[:, indices] / math.sqrt(d)

        return srht
    raise ValueError(m)


def makecalls(op, head):
    def classify(z):
        return head(z).argmax(1)

    def full(x):
        return head(op(x)).argmax(1)

    return (op, classify, full)
