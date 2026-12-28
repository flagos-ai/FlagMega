# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Build packed, gathered, and staged expert projections."""

from __future__ import annotations

from flagmega.compiler.importer.blocks.ffn import encoded_weight, expert_mlp, top_k_routes
from flagmega.ir import F


def packed_moe(value, weights, config, *, prefix, routed_bank=False):
    from flagmega.compiler.importer.models.qwen4_moe.decoder import linear

    logits = linear(value, weights["mlp.gate.weight"], output_dtype="float32", name=f"{prefix}_router_logits")
    scores, ids = top_k_routes(logits, config.num_experts_per_tok)

    def bank(part):
        weight = weights[f"mlp.experts.{part}_proj"]
        return encoded_weight(weight, dtype=value.type.dtype, encoding=weight.metadata.get("gguf_encoding"))

    routed = expert_mlp(value, ids, scores, *(bank(part) for part in ("gate", "up", "down")))
    router = weights["mlp.shared_expert_gate.weight"]
    if router.type.rank == 1:
        router = F.tensors.reshape(router, (1, config.hidden_size))
    shared_gate = F.math.sigmoid(linear(value, router, output_dtype=value.type.dtype))
    shared = dense_shared_expert(value, weights, shared_gate, prefix=prefix)
    return F.math.add(routed, F.tensors.cast(shared, routed.type.dtype), name=f"{prefix}_moe_output")


def dense_shared_expert(value, weights, shared_gate, *, prefix):
    from flagmega.compiler.importer.models.qwen4_moe.decoder import feature_slice, linear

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
