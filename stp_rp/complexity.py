"""Per-example arithmetic and deployed static storage in bytes."""


def cost(op, head="SVM"):
    D, d, b, c = op.cfg["D"], op.out_dim, op.cfg["n"], op.cfg["classes"]
    kind = op.method
    size = sum(t.numel() * t.element_size() for t in op.frontend_tensor_dict().values())
    if kind == "Identity":
        coeff = mul = add = 0
    elif kind == "SRP":
        coeff = mul = op.csr_data.numel()
        add = mul - int((op.csr_indptr.diff() > 0).sum())
    elif kind == "SRHT":
        coeff = op.N
        mul, add = op.N + d, op.N * (op.N.bit_length() - 1)
    elif kind == "TRP":
        coeff = (op.A.shape[0] + op.B.shape[0]) * d
        mul, add = (D + op.A.shape[0]) * d, (D - 1) * d
    elif kind in ("STPFixed", "STPTrainable"):
        coeff = (D // b) * (d // b)
        mul, add = coeff * b, coeff * b - d
    else:
        coeff = mul = D * d
        add = mul - d
    post = audio = extra = 0
    if head == "SVM":
        h = d * c
        head_bytes = 4 * (d + 1) * c
        post = d
        if D == 3200:
            audio, extra = 256, D
    elif head == "MLP":
        h = d * 128 + 128 * 64 + 64 * c
        head_bytes = 4 * (h + 128 + 64 + c)
    else:
        raise ValueError(head)
    return dict(
        projection_params=coeff,
        projection_B=size,
        head_B=head_bytes,
        input_scaler_B=audio,
        post_scaler_B=8 * post,
        total_B=size + head_bytes + 8 * post + audio,
        projection_mul=mul,
        projection_add=add,
        head_mul=h,
        head_add=h,
        total_mul=mul + h + post,
        total_add_sub=add + h + post,
        total_mul_max=mul + h + post + extra,
        total_add_sub_max=add + h + post + extra,
    )
