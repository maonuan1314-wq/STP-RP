"""ONNX graph construction for the batch-one Fashion-MNIST target."""

import struct
import numpy as np
from onnx import helper as H, numpy_helper as NH


class Graph:
    def __init__(self):
        self.nodes = []
        self.consts = []
        self.extra = False

    def c(self, n, a, dtype=None):
        self.consts.append(NH.from_array(np.asarray(a, dtype=dtype), name=n))
        return n

    def ints(self, n, v):
        return self.c(n, v, np.int64)

    def op(self, t, n, *x, **kw):
        self.nodes.append(H.make_node(t, list(x), [n], name=n, **kw))
        return n

    def shape(self, n, x, shape):
        return self.op("Reshape", n, x, self.ints(n + "_shape", shape))


def makefront(g, data):
    kind, D, d, b, n, scale = struct.unpack_from("<IIIIIf", data)

    def arr(dt, count=-1, off=24):
        return np.frombuffer(data, dt, count, off)

    x = "input"
    if kind == 0:
        z = x
    elif kind == 1:
        z = g.op("MatMul", "projection", x, g.c("W", arr("<f4").reshape(D, d)))
    elif kind == 2:
        blocks = g.shape("blocks", x, [D // b, b])
        kt = g.c("K_shared_T", arr("<f4").reshape(D // b, d // b).T.copy())
        z = g.shape("features", g.op("MatMul", "shared_product", kt, blocks), [1, d])
    elif kind == 3:
        v = arr("<f4", n)
        idx = arr("<i4", n, 24 + 4 * n)
        ptr = arr("<i4", d + 1, 24 + 8 * n)
        outputs = []
        for k, (start, end) in enumerate(zip(ptr[:-1], ptr[1:])):
            if start == end:
                outputs.append(g.c("zero" + str(k), [[0]], np.float32))
                continue
            q = str(k)
            selected = g.op("Gather", "g" + q, x, g.ints("i" + q, idx[start:end]), axis=1)
            outputs.append(g.op("MatMul", "p" + q, selected, g.c("w" + q, v[start:end, None])))
        z = g.op("Concat", "projection", *outputs, axis=1)
    elif kind == 4:
        idx = arr("<i4", d, 24 + n)
        if n > D:
            x = g.op("Concat", "padded", x, g.c("zeros", np.zeros((1, n - D), "f")), axis=1)
        z = g.op("Mul", "signed", x, g.c("sign", arr("i1", n).astype("f").reshape(1, n)))
        h = 1
        while h < n:
            q = str(h)
            sh = g.shape("pair" + q, z, [1, n // (2 * h), 2 * h])
            axis = g.ints("axis" + q, [2])
            mid = g.ints("mid" + q, [h])
            a = g.op("Slice", "plus" + q, sh, g.ints("start" + q, [0]), mid, axis)
            bb = g.op("Slice", "minus" + q, sh, mid, g.ints("end" + q, [2 * h]), axis)
            z = g.op(
                "Concat",
                "cat" + q,
                g.op("Add", "sum" + q, a, bb),
                g.op("Sub", "diff" + q, a, bb),
                axis=2,
            )
            h *= 2
        z = g.op(
            "Mul",
            "projection",
            g.op("Gather", "sample", g.shape("flat", z, [1, n]), g.c("indices", idx), axis=1),
            g.c("scale", np.float32(1 / np.sqrt(float(d)))),
        )
    elif kind == 5:
        a = arr("<f4", n * d).reshape(n, d)
        bmat = arr("<f4", -1, 24 + 4 * n * d).reshape(D // n, d)
        z = g.op("MatMul", "factor_b", g.shape("input_grid", x, [n, D // n]), g.c("B", bmat))
        z = g.op(
            "ReduceSum",
            "projection",
            g.op("Mul", "factor_a", z, g.c("A", a)),
            g.ints("reduction_axis", [0]),
            keepdims=1,
        )
    else:
        raise ValueError(kind)
    return z, D, d


def makehead(g, clf, z, d, data):
    if clf == "frontend":
        return z
    assert struct.unpack_from("<I", data)[0] == d
    p = np.frombuffer(data, "<f4", -1, 4)
    if clf == "MLP":
        for i, out in enumerate((128, 64, 10)):
            w, p = p[: out * d], p[out * d :]
            bias, p = p[:out], p[out:]
            z = g.op(
                "Gemm",
                "linear" + str(i),
                z,
                g.c(
                    (
                        "mlp_w"
                        if any(c.name in ("w0", "restore_row_order") for c in g.consts)
                        else "w"
                    )
                    + str(i),
                    w.reshape(out, d),
                ),
                g.c("b" + str(i), bias),
                transB=1,
            )
            if i < 2:
                z = g.op("Relu", "relu" + str(i), z)
            d = out
    else:
        mean, scale, w, bias = np.split(p, [d, 2 * d, 12 * d])
        p = []
        z = g.op(
            "Div", "scaled", g.op("Sub", "centered", z, g.c("mean", mean)), g.c("scale_head", scale)
        )
        z = g.op(
            "Gemm",
            "scores",
            z,
            g.c("svm_weights", w.reshape(10, d)),
            g.c("svm_bias", bias),
            transB=1,
        )
    assert not len(p)
    return z


def encode(m, s, d, b):
    def arr(key, ty="<f4"):
        a = s[key].detach().numpy()
        assert a.dtype == np.dtype(ty)
        return a.tobytes("C")

    kind = {
        "Identity": 0,
        "RP": 1,
        "DenseT": 1,
        "STPFixed": 2,
        "STPTrainable": 2,
        "SRP": 3,
        "SRHT": 4,
        "TRP": 5,
    }[m]
    n = 0
    if kind == 0:
        payload = b""
    if kind == 1:
        payload = arr("W")
    if kind == 2:
        payload = arr("K")
    if kind == 3:
        n = s["csr_data"].numel()
        payload = arr("csr_data") + arr("csr_indices", "<i4") + arr("csr_indptr", "<i4")
    if kind == 4:
        n = s["signs"].numel()
        payload = arr("signs", "i1") + arr("indices", "<i4")
    if kind == 5:
        n = s["A"].shape[0]
        payload = arr("A") + arr("B")
    assert len(payload) == sum(t.numel() * t.element_size() for t in s.values())
    return struct.pack("<IIIIIf", kind, 784, d, b, n, 1.0) + payload


def grouped_csr(g, blob):
    kind, D, d, _, nnz, _ = struct.unpack_from("<IIIIIf", blob)
    assert kind == 3 and (D, d) == (784, 392)
    values = np.frombuffer(blob, "<f4", nnz, 24)
    indices = np.frombuffer(blob, "<i4", nnz, 24 + 4 * nnz)
    ptr = np.frombuffer(blob, "<i4", d + 1, 24 + 8 * nnz)
    counts = np.diff(ptr)
    assert (
        counts.min() > 0
        and ptr[0] == 0
        and ptr[-1] == len(values)
        and 0 <= indices.min() <= indices.max() < D
    )
    outputs = []
    order = []
    seen = []
    for k in np.unique(counts):
        rows = np.flatnonzero(counts == k)
        offsets = ptr[rows, None] + np.arange(k)
        idx = indices[offsets]
        val = values[offsets]
        key = "n" + str(k)
        v = g.op("Gather", key + "_x", "input", g.c(key + "_indices", idx.reshape(-1)), axis=1)
        products = g.op("Mul", key + "_p", v, g.c(key + "_values", val.reshape(1, -1)))
        matrix = g.shape(key + "_rows", products, [len(rows), int(k)])
        z = g.op("ReduceSum", key + "_sum", matrix, g.ints(key + "_axis", [1]), keepdims=0)
        outputs.append(g.shape(key + "_out", z, [1, len(rows)]))
        order.extend(rows)
        seen.extend(offsets.reshape(-1))
    assert np.array_equal(np.sort(seen), np.arange(nnz))
    assert np.array_equal(np.sort(order), np.arange(d))
    grouped = g.op("Concat", "row_groups", *outputs, axis=1)
    out = g.op(
        "Gather",
        "projection",
        grouped,
        g.c("restore_row_order", np.argsort(order).astype("int32")),
        axis=1,
    )
    return out, D, d, nnz, len(outputs)
