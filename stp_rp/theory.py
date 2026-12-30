"""Controlled spectra from the geometric verification study."""

import math
import numpy as np

SEED = 20261216


def stream(key, base=SEED):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(base, spawn_key=tuple(key))))


def spectrum(x):
    # Input is [observations,r,b]. No materialization of a Kronecker product.
    q = (x * x).sum(axis=(-2, -1), dtype="f8")
    g = x.swapaxes(-1, -2) @ x
    e = (q * q) / (g * g).sum(axis=(-2, -1), dtype="f8")
    assert np.all(q > 0) and np.all(np.isfinite(e))
    assert np.min(e) > 1 - 1.0e-11 and np.max(e) <= min(x.shape[1:]) + 1e-11
    return q, e


def qr(kind):
    key = (1, 0, kind)
    a = stream(key).standard_normal((28, 28))
    q, r = np.linalg.qr(a)
    q *= np.where(np.diag(r) < 0.0, -1.0, 1.0)[None, :]
    assert np.max(abs(q.T @ q - np.eye(28))) < 2e-12 and np.min(np.diag(q.T @ a)) > 0
    return q


def controlled():
    ranks = np.array([1, 2, 4, 7, 14, 21, 28])
    u, v = qr(0), qr(1)
    x = np.stack([(u[:, :h] * (1 / math.sqrt(h))) @ v[:, :h].T for h in ranks])
    q, e = spectrum(x)
    return x, q, e
