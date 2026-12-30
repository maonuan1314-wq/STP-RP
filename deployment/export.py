"""Build the original batch-one FP32 ONNX graphs, including the shared STP matrix."""

import struct
import onnx
from onnx import helper as H, TensorProto as TP

from .graph import Graph, encode, grouped_csr, makefront, makehead
from .models import operators


def build(bundle, projection_only=False):
    s = bundle
    if projection_only and s["method"] == "Identity":
        raise ValueError("Identity has no projection")
    d = s["d"]
    blob = encode(s["method"], s["front"], d, s["b"])
    g = Graph()
    if s["method"] == "SRP" and d == 392 and (s["front"]["csr_indptr"].diff() > 0).all():
        z, _, _, _, _ = grouped_csr(g, blob)
    else:
        z, _, _ = makefront(g, blob)
    if projection_only:
        name, last, width = "fmnist_projection", z, d
    else:
        _, _, w = operators(s)
        keys = (
            ("mean", "scale", "coef", "intercept")
            if s["head"] == "SVM"
            else ("W0", "b0", "W1", "b1", "W2", "b2")
        )
        packed = struct.pack("<I", d) + b"".join(
            w[k].numpy().astype("<f4", copy=False).tobytes() for k in keys
        )
        last = makehead(g, s["head"], z, d, packed)
        name, width = "fmnist_inference", 10

    def val(key, n):
        return H.make_tensor_value_info(key, TP.FLOAT, [1, n])

    graph = H.make_graph(g.nodes, name, [val("input", 784)], [val(last, width)], g.consts)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 13)], producer_name="STP-RP")
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
