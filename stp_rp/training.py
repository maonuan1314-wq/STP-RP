"""Selected-checkpoint training, final SVM refit and inference bundles."""

import math
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from .classifiers import decision, fit_linear, hinge, make_mlp, objective, sign
from .complexity import cost
from .metrics import evaluate

LEARNED = ("DenseT", "STPTrainable")


def _state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


@torch.no_grad()
def _scale(front, x):
    """Fit once on the initial projection. The final SVM uses a fresh scaler."""
    sc = StandardScaler()
    for batch in x.split(512):
        sc.partial_fit(front(batch).cpu().numpy())
    return tuple(
        torch.as_tensor(a, dtype=torch.float32, device=x.device) for a in (sc.mean_, sc.scale_)
    )


def optimize(front, train, val, head_type, C, device="cpu", epochs=100):
    """Follow the joint squared-hinge loop or run portable single-seed MLP training.

    For five-lane Fashion-MNIST MLP training see mlp_cuda.fit_group.
    Only training and validation arrays enter checkpoint selection.
    """
    svm = head_type == "SVM"
    if svm and front.method not in LEARNED:
        return None, []
    if front.method == "SRP":
        device = "cpu"
    front.to(device)
    x, y, v, yv = [torch.from_numpy(a).to(device) for a in (*train, *val)]
    seed = front.seed
    k = front.cfg["classes"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if svm:
        p = next(front.parameters())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9500 + seed)
            head = nn.Linear(front.out_dim, k).to(device)
        model = SimpleNamespace(head=head)
        settings = {"C": C, "N": len(y)}
        labels = sign(y, k)
        mean, scale = _scale(front, x)
        opt = torch.optim.Adam(
            [dict(params=[p], lr=0.0003), dict(params=list(head.parameters()), lr=0.001)],
            weight_decay=0.0,
            fused=x.is_cuda,
        )

        def logits(t):
            return head((front(t) - mean) / scale)
    else:
        head = make_mlp(front.out_dim, seed).to(device)
        groups = [dict(params=list(head.parameters()), lr=0.001)]
        if front.method in LEARNED:
            groups.append(dict(params=list(front.parameters()), lr=0.0003))
        opt = torch.optim.AdamW(groups, weight_decay=0.001)
        order_rng = np.random.default_rng(35000 + seed)
        flip_rng = np.random.default_rng(45000 + seed)

        def logits(t):
            return head(front(t))

    best = reference = math.inf
    wait = 0
    history = []
    for epoch in range(1, epochs + 1):
        front.train()
        head.train()
        if svm:
            order = torch.randperm(len(y), generator=gen).to(device)
        else:
            order = torch.from_numpy(order_rng.permutation(len(x))).to(device)
            flips = torch.from_numpy(flip_rng.integers(0, 2, len(y), dtype="i8")).to(device)
        for offset, ids in enumerate(order.split(128)):
            opt.zero_grad(set_to_none=True)
            batch = x[ids]
            if svm:
                loss, _, _ = objective(settings, model, p, logits(batch), labels[ids])
            else:
                mask = flips[offset * 128 : offset * 128 + len(ids)].bool()
                batch[mask] = batch[mask].reshape(-1, 28, 28).flip(2).reshape(-1, 784)
                loss = F.cross_entropy(logits(batch), y[ids])
            loss.backward()
            opt.step()

        front.eval()
        head.eval()
        with torch.no_grad():
            scores = torch.cat([logits(t) for t in v.split(512)])
            losses = (
                hinge(scores, sign(yv, k)) if svm else F.cross_entropy(scores, yv, reduction="none")
            )
            value = float(losses.double().mean())
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite validation loss")
        if value < best:
            best = value
            best_front, best_head = _state(front), _state(head)
            be = epoch
        if value < reference - 0.0001:
            reference = value
            wait = 0
        else:
            wait += 1
        history.append(dict(epoch=epoch, val_loss=value, best_epoch=be, patience_count=wait))
        if wait >= 15:
            break
    front.cpu().load_state_dict(best_front)
    head.cpu().load_state_dict(best_head)
    return head.eval(), history


@torch.no_grad()
def finish(front, head_type, net, data, cfg, threads=4):
    """Freeze the selected projection. Return metrics and a portable CPU checkpoint."""
    front.cpu().eval()

    def features(x):
        return torch.cat([front(t) for t in torch.from_numpy(x).split(512)]).numpy()

    stats = cost(front, head_type)
    if head_type == "SVM":
        x, y = data["train"]
        initial = features(x)
        fitted = fit_linear(initial, y, cfg["C"], threads)
        head = {k: torch.from_numpy(a) for k, a in fitted.items()}
    else:
        net.cpu().eval()
        head = _state(net)
    for split, (x, y) in data.items():
        if head_type == "SVM":
            z = initial if split == "train" else features(x)
            pred, _ = decision(z, fitted)
        else:
            z = torch.from_numpy(features(x))
            pred = torch.cat([net(t).argmax(1) for t in z.split(512)]).numpy()
        stats.update(evaluate(split, y, pred))
    state = {k: v.detach().cpu() for k, v in front.frontend_tensor_dict().items()}
    bundle = dict(
        dataset=cfg["dataset"],
        method=front.method,
        seed=front.seed,
        D=cfg["D"],
        d=front.out_dim,
        b=front.cfg["n"] if front.method.startswith("STP") else 0,
        head=head_type,
        front=state,
        weights=head,
    )
    return bundle, stats
