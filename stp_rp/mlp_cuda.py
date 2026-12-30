"""Archived five-lane CUDA Graph implementation for the Fashion-MNIST runs."""

import hashlib
import json
import csv
import io
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch as T
from torch import nn
from torch.nn import functional as F


from .classifiers import make_classifier
from .projections import CompressionModel

SEEDS = range(5)
S, BATCH, EPOCHS = 5, 128, 100
PAT = 15
DELTA = 0.0001
progress = None
CACHED = ("SRHT", "TRP", "SRP")
LEARNED = ("DenseT", "STPTrainable")
METHODS = ("RP", "STPFixed", "DenseT", "STPTrainable", "Identity", *CACHED)


def tensor_sha256(tensors):
    h = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(json.dumps(list(a.shape)).encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _array_hash(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(json.dumps(list(a.shape)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


class _WithHead(CompressionModel):
    def forward(self, x):
        return self.head(self.forward_features(x))


def make_front(method, d, b, seed):
    width = 392 if method == "Identity" else d
    n = b or 28
    cfg = dict(D=784, d=width, n=n, p=784 // n, q=width // n, classes=10, D1=28, D2=28)
    net = _WithHead(cfg, method, seed)
    net.head = make_classifier(net.out_dim, 10, [128, 64], seed)
    if method == "SRP":
        net._timing_csr = net.scipy_csr()
    return net


def _model(method, d, b, seed):
    net = make_front(method, d, b, seed)
    old = list(net.head)
    net.head = nn.Sequential(old[0], nn.BatchNorm1d(128), *old[1:4], nn.BatchNorm1d(64), *old[4:])
    if [x.p for x in net.head if isinstance(x, nn.Dropout)] != [0.2, 0.2]:
        raise ValueError("Expected 0.2 dropout in both hidden layers")
    return net


def _restore(method, d, b, seed, src):
    model = _model(method, d, b, seed)
    state = T.load(src, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_mlp(method, d, b, seed, out):
    """Rebuild a CPU eval model with its full, unfused projection and BN state."""
    return _restore(method, d, b, seed, Path(out) / f"best_{seed}.pt")


def _schedule(n, epochs):
    plan = np.empty((2, S, epochs, n), dtype=np.int64)
    audit = []
    for seed in SEEDS:
        rng = np.random.default_rng(35000 + seed)
        for e in range(epochs):
            plan[0, seed, e] = rng.permutation(n)
        flip = np.random.default_rng(45000 + seed)
        plan[1, seed] = flip.integers(0, 2, size=(epochs, n), dtype="i8")
        audit.append(
            dict(order=_array_hash(plan[0, seed]), augmentation=_array_hash(plan[1, seed]))
        )
    full = n // BATCH * BATCH
    assert (n, full, n - full) == (54000, 53888, 112)
    batches = (
        plan[:, :, :, :full]
        .reshape(2, S, epochs * (n // BATCH), BATCH)
        .transpose(2, 0, 1, 3)
        .copy()
    )
    tails = plan[:, :, :, full:].transpose(2, 0, 1, 3).copy()
    assert np.array_equal(
        batches.transpose(1, 2, 0, 3).reshape(2, S, epochs, full), plan[:, :, :, :full]
    )
    assert np.array_equal(tails.transpose(1, 2, 0, 3), plan[:, :, :, full:])
    return T.from_numpy(batches).cuda(), T.from_numpy(tails).cuda(), audit


class _Parallel(nn.Module):
    """Independent optimizer tensors and BN channels, vectorized over seeds."""

    def __init__(self, networks):
        super().__init__()
        model = networks[0]
        self.method, self.c = model.method, model.cfg
        states = [net.state_dict() for net in networks]
        trainable = set(dict(model.named_parameters()))
        self.names = {}
        for key in states[0]:
            # Cached fixed projections stay on their original CPU modules. In
            # particular, sparse CSR buffers can have seed-specific lengths.
            if self.method in CACHED and not key.startswith("head."):
                continue
            attr = f"v{len(self.names)}"
            self.names[key] = attr
            data = T.stack([p[key] for p in states])
            if key in trainable:
                self.register_parameter(attr, nn.Parameter(data))
            else:
                self.register_buffer(attr, data)
        self.keys_trainable = list(dict(model.named_parameters()))

    def get(self, key):
        return getattr(self, self.names[key])

    def groups(self):
        head = [self.get(k) for k in self.keys_trainable if k.startswith("head.")]
        front = [self.get(k) for k in self.keys_trainable if not k.startswith("head.")]
        groups = [dict(params=head, lr=0.001)]
        if front:
            groups.append(dict(params=front, lr=0.0003))
        return groups

    def forward(self, x, mask=None):
        n = x.shape[1]
        if self.method.startswith("STP"):
            b, p, q = self.c["n"], self.c["p"], self.c["q"]
            blocks = x.reshape(S, n, p, b).transpose(2, 3).reshape(S, n * b, p)
            projected = T.bmm(blocks, self.get("K"))
            x = projected.view(S, n, b, q).transpose(2, 3).reshape(S, n, b * q)
        elif self.method in ("RP", "DenseT"):
            x = T.bmm(x, self.get("W"))
        # For Identity, x holds the pixels. For CACHED, it holds the features.
        for j in (0, 4, 8):
            base = f"head.{j}."
            x = T.baddbmm(
                self.get(base + "bias").unsqueeze(1), x, self.get(base + "weight").transpose(1, 2)
            )
            if j == 8:
                break
            bn = f"head.{j + 1}."
            if self.training:
                self.get(bn + "num_batches_tracked").add_(1)
            stats = [
                self.get(bn + k).reshape(-1)
                for k in ("running_mean", "running_var", "weight", "bias")
            ]
            x = F.batch_norm(
                x.transpose(0, 1).reshape(n, -1),
                *stats,
                training=self.training,
                momentum=0.1,
                eps=1e-5,
            )
            x = F.relu(x.view(n, S, -1).transpose(0, 1))
            if self.training:
                x = x * (mask[:, :, :128] if j == 0 else mask[:, :, 128:])
        return x


@T.no_grad()
def _cache(networks, x, v):
    """Only slot 1 contains flipped fit images. Validation is never augmented."""
    n = len(x)
    data = T.empty((S, 2 * n + len(v), networks[0].out_dim), device="cuda")
    for seed, net in enumerate(networks):
        # Keep the original CPU CSR path and batched GPU SRHT/TRP formulas.
        cpu = net.method == "SRP"
        if not cpu:
            net.cuda()
        for off, arr in ((0, x), (n, x), (2 * n, v)):
            for i, raw in enumerate(T.from_numpy(arr).split(512)):
                t = raw if cpu else raw.cuda()
                if off == n:
                    t = t.view(-1, 28, 28).flip(2).reshape(-1, 784)
                data[seed, off + 512 * i : off + 512 * i + len(t)].copy_(net.forward_features(t))
        net.cpu()
    return data


@T.no_grad()
def _eval_parallel(net, data, targets):
    net.eval()
    logits = T.cat([net(z) for z in data.split(2048, dim=1)], dim=1)
    ce = (
        F.cross_entropy(logits.flatten(0, 1), targets.repeat(S), reduction="none")
        .view(S, -1)
        .double()
        .mean(1)
    )
    acc = (logits.argmax(2) == targets[None, :]).double().mean(1) * 100
    return T.stack((ce, acc), dim=1)


@T.no_grad()
def _eval_one(net, v, targets):
    # Recompute all projections from pixels, independent of the training cache.
    if net.method == "SRP":
        features = net.forward_features(T.from_numpy(v))
        head = net.head.cuda()
        logits = T.cat([head(t.cuda()) for t in features.split(1024)])
    else:
        net.cuda()
        logits = T.cat([net(t.cuda()) for t in T.from_numpy(v).split(1024)])
    ce = F.cross_entropy(logits, targets, reduction="none").double().mean()
    acc = (logits.argmax(1) == targets).double().mean() * 100
    return float(ce), float(acc)


def _train(method, d, b, x, y, v, yv, epochs):
    n, steps = len(x), len(x) // BATCH
    nets = [_model(method, d, b, i) for i in SEEDS]
    initial = [model.state_dict() for model in nets]
    z = _Parallel(nets).cuda()
    opt = T.optim.AdamW(z.groups(), weight_decay=0.001, fused=True, capturable=True)
    Y, W = T.from_numpy(y).cuda(), T.from_numpy(yv).cuda()
    if method in CACHED:
        cache = _cache(nets, x, v)
        fit, val = cache[:, :n], cache[:, 2 * n :]
        seeds = T.arange(S, device="cuda")[:, None]

        def get_batch(which):
            idx, aug = which[0], which[1]
            return cache[seeds, idx + aug * n], Y[idx]
    else:
        X = T.from_numpy(x).cuda()
        fit = X.unsqueeze(0).expand(S, -1, -1)
        val = T.from_numpy(v).cuda().unsqueeze(0).expand(S, -1, -1)
        pad = F.pad(X, (0, 1))
        pixels = T.arange(784, device="cuda").view(28, 28)
        maps = T.stack((pixels, pixels.flip(1))).reshape(2, 784)

        def get_batch(which):
            idx, aug = which[0], which[1]
            return T.gather(pad[idx], 2, maps[aug]), Y[idx]

    schedule, tails, audit = _schedule(n, epochs)
    batch = schedule[0].clone()

    def step(which=batch):
        opt.zero_grad(set_to_none=True)
        bx, by = get_batch(which)
        mask = (T.rand(S, which.shape[-1], 192, device="cuda") >= 0.2).float() * 1.25
        logits = z(bx, mask)
        # Sum independent per-seed means. Dividing by S would change gradients.
        loss = (
            F.cross_entropy(logits.flatten(0, 1), by.flatten(), reduction="sum") / which.shape[-1]
        )
        loss.backward()
        opt.step()
        return mask, loss

    for _ in range(3):
        step()
    T.cuda.synchronize()
    graph = T.cuda.CUDAGraph()
    with T.cuda.graph(graph, stream=T.cuda.current_stream()):
        masks, loss = step()

    # Discard graph warm-up. Restore all initial parameters, BN buffers,
    # Adam moments and counters before resetting the paired dropout stream.
    with T.no_grad():
        for key in z.names:
            z.get(key).copy_(T.stack([item[key] for item in initial]))
        for state in opt.state.values():
            for value in state.values():
                value.zero_()
    for seed in SEEDS:
        if any(not T.equal(z.get(k)[seed].cpu(), initial[seed][k]) for k in z.names):
            raise RuntimeError("Warm-up state was not restored")
    T.cuda.manual_seed(123435)
    refs = [math.inf] * S
    idle = [0] * S
    stop = [None] * S
    best = [math.inf] * S
    selected = [None] * S
    saved = {k: T.empty_like(z.get(k)) for k in z.names}
    last_states = [None] * S
    history, sample_masks = [], []
    for epoch in range(1, epochs + 1):
        z.train()
        for i in range((epoch - 1) * steps, epoch * steps):
            batch.copy_(schedule[i])
            graph.replay()
            if i < 2:
                sample_masks.append(masks.clone())
        # Run the last 112 TRAIN rows eagerly on the same stream and AdamW state.
        proj = None if method not in LEARNED else z.get("K" if method == "STPTrainable" else "W")
        if proj is not None:
            before = proj.detach().clone()
        _, tail_loss = step(tails[epoch - 1])
        if not math.isfinite(float(tail_loss.detach())):
            raise ArithmeticError("tail CE")
        if proj is not None:
            gn = proj.grad.detach().flatten(1).norm(dim=1).cpu().tolist()
            dn = (proj.detach() - before).flatten(1).norm(dim=1).cpu().tolist()
        metrics = T.cat((_eval_parallel(z, fit, Y), _eval_parallel(z, val, W)), 1).cpu().numpy()
        if not np.isfinite(metrics).all() or not math.isfinite(float(loss.detach())):
            raise ArithmeticError((method, d, b, epoch))
        for seed, both in enumerate(metrics):
            # Stopped lanes in the batched kernels are padding only. No scores or
            # parameter updates after a seed stops enter its history or checkpoint.
            if stop[seed] is not None:
                continue
            tc, ta, vc, va = map(float, both)
            if vc < refs[seed] - DELTA:
                refs[seed], idle[seed] = vc, 0
            else:
                idle[seed] += 1
            if idle[seed] >= PAT or epoch == epochs:
                stop[seed] = epoch
                last_states[seed] = {
                    k: z.get(k)[seed].detach().cpu().clone() if k in z.names else src.clone()
                    for k, src in initial[seed].items()
                }
            row = dict(
                dataset="Fashion-MNIST",
                method=method,
                d=d,
                b=b,
                seed=seed,
                epoch=epoch,
                train_ce=tc,
                val_ce=vc,
                train_acc=ta,
                val_acc=va,
            )
            row.update(updates=epoch * (steps + 1), tail_n=112, grad_tail="", delta_tail="")
            if proj is not None:
                assert math.isfinite(gn[seed]) and math.isfinite(dn[seed])
                row.update(grad_tail=gn[seed], delta_tail=dn[seed])
            history.append(row)
            if vc < best[seed]:
                best[seed], selected[seed] = vc, row
                with T.no_grad():
                    for k in z.names:
                        saved[k][seed].copy_(z.get(k)[seed])

        if progress is not None:
            progress(epoch, list(stop), [r["epoch"] for r in selected], list(best))
        if all(x is not None for x in stop):
            break
    assert epoch == max(stop) and len(history) == sum(stop)
    if not all(int(st["step"]) == epoch * (steps + 1) for st in opt.state.values()):
        raise RuntimeError("Optimizer update count mismatch")
    checks = [_array_hash(t.cpu().numpy()) for t in sample_masks]
    if len(set(checks)) != 2 or T.unique(sample_masks[0].reshape(S, -1), dim=0).size(0) != S:
        raise RuntimeError("Expected distinct dropout masks across batches and seeds")

    records, states = [], []
    for seed, row in enumerate(selected):
        state = {
            k: saved[k][seed].detach().cpu().clone() if k in saved else val.clone()
            for k, val in initial[seed].items()
        }
        for k in state:
            if "num_batches_tracked" in k:
                if int(z.get(k)[seed]) != epoch * (steps + 1) or int(state[k]) != row["epoch"] * (
                    steps + 1
                ):
                    raise RuntimeError("BatchNorm counter mismatch")
            if not k.startswith("head.") and T.equal(state[k], initial[seed][k]) == (
                method in LEARNED
            ):
                raise RuntimeError(("Projection update mismatch", k))
        if T.equal(state["head.0.weight"], initial[seed]["head.0.weight"]):
            raise RuntimeError("Classifier stayed at initialization")
        front = nets[seed].frontend_tensor_dict()
        weights = [
            value for k, value in initial[seed].items() if k.startswith("head.") and value.ndim == 2
        ]
        linear = {f"layer_{i}": t for i, t in enumerate(weights)}
        records.append(
            dict(
                seed=seed,
                stopped_epoch=stop[seed],
                group_epochs=epoch,
                reason="patience" if idle[seed] >= PAT else "cap",
                wait=idle[seed],
                best_epoch=row["epoch"],
                best_ce=row["val_ce"],
                best_acc=row["val_acc"],
                train_ce=row["train_ce"],
                train_acc=row["train_acc"],
                val_ce=row["val_ce"],
                val_acc=row["val_acc"],
                initial_front=tensor_sha256(front),
                initial_linear=tensor_sha256(linear),
                selected_front=tensor_sha256({k: state[k] for k in front}),
                selected_state=tensor_sha256(state),
                dropout=checks,
                checkpoint=f"best_{seed}.pt",
                **audit[seed],
            )
        )
        states.append(state)
    return records, states, history, last_states


def _run(method, d, b, x, y, v, yv, out, epochs):
    T.use_deterministic_algorithms(True)
    T.backends.cuda.matmul.allow_tf32 = False
    T.backends.cudnn.allow_tf32 = False
    stream = T.cuda.Stream()
    stream.wait_stream(T.cuda.current_stream())
    with T.cuda.stream(stream):
        records, states, history, last_states = _train(method, d, b, x, y, v, yv, epochs)
        targets = T.from_numpy(yv).cuda()
        for row, state in zip(records, states):
            seed = row["seed"]
            if out is None:
                buf = io.BytesIO()
                T.save(state, buf)
                buf.seek(0)
                net = _restore(method, d, b, seed, buf)
            else:
                with (out / row["checkpoint"]).open("xb") as handle:
                    T.save(state, handle)
                last = last_states[seed]
                assert all(
                    int(value) == row["stopped_epoch"] * 422
                    for key, value in last.items()
                    if "num_batches_tracked" in key
                )
                row["last_state"] = tensor_sha256(last)
                T.save(last, out / f"last_{seed}.pt")
                net = load_mlp(method, d, b, seed, out)
            if tensor_sha256(net.state_dict()) != row["selected_state"]:
                raise RuntimeError("Checkpoint readback mismatch")
            ce, acc = _eval_one(net, v, targets)
            if not (abs(ce - row["best_ce"]) < 1e-5 and abs(acc - row["best_acc"]) < 0.034):
                raise ArithmeticError(("Restored VAL metrics", method, seed, ce, acc, row))
            row.update(restore_ce=ce, restore_acc=acc)
    stream.synchronize()
    if out is not None:
        with (out / "history.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    return records


def fit_group(method, d, b, x, y, v, yv, out):
    """Fit 5 seeds to individual stopping points with cap 100. Never select across seeds."""
    out = Path(out)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty directory: {out}")
    for arr, labels, size in ((x, y, 54000), (v, yv, 6000)):
        if (
            arr.shape != (size, 784)
            or arr.dtype != np.float32
            or labels.shape != (size,)
            or labels.dtype != np.int64
            or not arr.flags.c_contiguous
            or not labels.flags.c_contiguous
        ):
            raise ValueError("Expected contiguous FP32 images and int64 labels")
    return _run(method, d, b, x, y, v, yv, out, EPOCHS)
