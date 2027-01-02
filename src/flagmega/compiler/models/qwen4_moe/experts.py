# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Build packed, gathered, and staged expert projections."""

from __future__ import annotations

from flagmega.compiler.core.importer.blocks.ffn import encoded_weight, expert_mlp, top_k_routes
from flagmega.ir import DType, F


def packed_moe(value, weights, config, *, prefix, routed_bank=False):
    from flagmega.compiler.models.qwen4_moe.decoder import linear

    logits = linear(value, weights["mlp.gate.weight"], output_dtype="float32", name=f"{prefix}_router_logits")
    scores, ids = top_k_routes(logits, config.num_experts_per_tok)

    banks = tuple(weights[f"mlp.experts.{part}_proj"] for part in ("gate", "up", "down"))
    encodings = tuple(weight.metadata.get("gguf_encoding") for weight in banks)
    if (value.type.dtype == DType.FLOAT32 and value.type.shape[0].fixed_value == 1
            and encodings[:2] == ("IQ4_XS", "IQ4_XS") and encodings[2] in {"IQ4_XS", "Q5_K"}):
        routed = q8_routed_moe(value, ids, scores, *banks)
    else:
        encoded = (encoded_weight(weight, dtype=value.type.dtype, encoding=encoding)
                   for weight, encoding in zip(banks, encodings, strict=True))
        routed = expert_mlp(value, ids, scores, *encoded)
    router = weights["mlp.shared_expert_gate.weight"]
    if router.type.rank == 1:
        router = F.tensors.reshape(router, (1, config.hidden_size))
    shared_gate = F.math.sigmoid(linear(value, router, output_dtype=value.type.dtype))
    shared = dense_shared_expert(value, weights, shared_gate, prefix=prefix)
    return F.math.add(routed, F.tensors.cast(shared, routed.type.dtype), name=f"{prefix}_moe_output")



def q8_routed_moe(value, ids, scores, gate_bank, up_bank, down_bank):
    """Express packed singleton routes with their per-projection GGUF activation rounding."""
    from flagmega.compiler.models.qwen4_moe.decoder import feature_slice, linear

    def flatten(bank):
        experts, rows, row_bytes = (dim.fixed_value for dim in bank.type.shape)
        return F.tensors.reshape(bank, (experts, rows * row_bytes))

    def project(activation, bank, flat_bank, index):
        selected = F.nn.embedding(index, flat_bank)
        rows = F.tensors.reshape(selected, bank.type.shape[1:], metadata=bank.metadata)
        return linear(activation, rows, output_dtype=DType.FLOAT32)

    routes = ids.type.shape[1].fixed_value
    flat_gate, flat_up, flat_down = map(flatten, (gate_bank, up_bank, down_bank))
    indices = tuple(F.tensors.reshape(feature_slice(ids, route, route + 1), (1,)) for route in range(routes))
    hidden = F.tensors.concat(*(
        F.math.mul(F.math.silu(project(value, gate_bank, flat_gate, index)),
                   project(value, up_bank, flat_up, index)) for index in indices
    ), axis=0)
    terms = []
    for route, index in enumerate(indices):
        row = F.tensors.slice(hidden, starts=(route,), ends=(route + 1,), axes=(0,))
        projected = project(row, down_bank, flat_down, index)
        score = F.tensors.broadcast_to(feature_slice(scores, route, route + 1), shape=projected.type.shape)
        terms.append(F.math.mul(projected, score))
    result, *rest = terms
    for term in rest:
        result = F.math.add(result, term)
    return result


def dense_shared_expert(value, weights, shared_gate, *, prefix):
    from flagmega.compiler.models.qwen4_moe.decoder import feature_slice, linear

    if "mlp.shared_expert.gate_up_proj.weight" in weights:
        weight = weights["mlp.shared_expert.gate_up_proj.weight"]
        name = f"{prefix}_shared_gate_up"
        gate_up = linear(value, weight, name=name)
        width = gate_up.type.shape[-1].fixed_value // 2
        activated = F.math.mul(F.math.silu(feature_slice(gate_up, 0, width)), feature_slice(gate_up, width, None))
    else:
        gate = F.math.silu(linear(value, weights["mlp.shared_expert.gate_proj.weight"]))
        up = linear(value, weights["mlp.shared_expert.up_proj.weight"])
        activated = F.math.mul(gate, up)
    down = linear(activated, weights["mlp.shared_expert.down_proj.weight"])
    shape = tuple(dim.fixed_value if dim.is_fixed else dim for dim in down.type.shape)
    broadcast = F.tensors.broadcast_to(shared_gate, shape=shape)
    return F.math.mul(down, broadcast,
                      name=f"{prefix}_shared_experts")
