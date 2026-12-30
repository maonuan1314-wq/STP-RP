"""Classifier building blocks from the Fashion and joint SVM runs."""

import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler


def make_classifier(input_dim, classes, hidden_dims, seed):
    if list(hidden_dims) not in ([64], [128, 64]):
        raise ValueError("Unregistered classifier")
    torch.manual_seed(int(seed))
    widths = [int(input_dim)] + list(hidden_dims) + [int(classes)]
    layers = []
    for j, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
        layers.append(nn.Linear(a, b))
        if j < len(widths) - 2:
            layers.extend([nn.ReLU(), nn.Dropout(0.2)])
    return nn.Sequential(*layers)


def sign(y, k):
    return 2 * torch.nn.functional.one_hot(y, k).float() - 1


def hinge(scores, signs):
    return (1 - signs * scores).clamp_min(0).square().sum(dim=1)


def objective(j, n, p, sc, signs):
    data = hinge(sc, signs).mean()
    reg = (p.square().sum() + n.head.weight.square().sum() + n.head.bias.square().sum()) * (
        0.5 / (j["C"] * j["N"])
    )
    return data + reg, data, reg


def make_mlp(width, seed):
    old = list(make_classifier(width, 10, [128, 64], seed))
    return nn.Sequential(old[0], nn.BatchNorm1d(128), *old[1:4], nn.BatchNorm1d(64), *old[4:])


def fit_linear(x, y, C, threads=4):
    """Fit a regularized-bias, primal L2-loss OvR SVM in native class order."""
    from liblinear import liblinear as ll
    from liblinear.liblinearutil import train

    if x.dtype != np.float32 or len(y) != len(x) or len(np.unique(y)) < 3:
        raise ValueError("Expected FP32 features and at least three classes")
    scaler = StandardScaler().fit(x)
    X = scaler.transform(x).astype(np.float64)
    par = ll.parameter(f"-s 2 -c {C} -B 1 -e 0.0001 -m {threads} -q")
    prob = ll.problem(y, csr_matrix(X), bias=par.bias)
    error = ll.liblinear.check_parameter(prob, par)
    if error:
        raise ValueError(error)
    model = train(prob, par)
    raw = list(map(int, model.get_labels()))
    order = np.argsort(raw)
    w = (
        np.ctypeslib.as_array(model.w, shape=((model.nr_feature + 1) * model.nr_class,))
        .reshape(model.nr_feature + 1, model.nr_class)
        .copy()
    )
    coef = np.ascontiguousarray(w[:-1].T[order])
    intercept = w[-1, order].copy()
    return dict(
        coef=coef,
        intercept=intercept,
        classes=np.array(raw, dtype="i4")[order],
        mean=scaler.mean_,
        scale=scaler.scale_,
    )


def decision(x, head):
    z = x.astype(np.float32, copy=True)
    z -= head["mean"]
    z /= head["scale"]
    scores = z.astype(np.float64) @ head["coef"].T + head["intercept"]
    return head["classes"][scores.argmax(axis=1)], scores
