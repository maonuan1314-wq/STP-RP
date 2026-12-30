"""FP64 batch normalization folding with FP32 inference weights."""

import torch
from torch.nn import functional as nnf


def fold(head):
    result = {}
    for i, (li, bn) in enumerate([(0, 1), (4, 5), (8, None)]):
        layer = head[li]
        w = layer.weight.detach()
        b = layer.bias.detach()
        if bn is not None:
            a = head[bn]
            assert not a.training
            scale = a.weight.detach().double() / torch.sqrt(a.running_var.double() + a.eps)
            w = (w.double() * scale[:, None]).float()
            b = ((b.double() - a.running_mean.double()) * scale + a.bias.detach().double()).float()
        result["W" + str(i)] = w.contiguous()
        result["b" + str(i)] = b.contiguous()
    return result


def folded(x, w):
    for k in ["0", "1", "2"]:
        x = nnf.linear(x, w["W" + k], w["b" + k])
        if k != "2":
            x = x.relu()
    return x
