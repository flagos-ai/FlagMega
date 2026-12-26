# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Build packed, gathered, and staged expert projections."""

from __future__ import annotations

from flagmega.importer.blocks.ffn import top_k_routes
from flagmega.importer.models.qwen3_5.decoder import linear as dense_linear
from flagmega.ir import DType, F


def packed_moe(value, weights, config, *, prefix, routed_bank=False):
    """Select expert matrices by copying packed rows, then run native GEMVs."""
    from flagmega.importer.models.qwen4_moe.decoder import _fixed_tokens

    if routed_bank:
        logits = _router_logits(value, weights, prefix=prefix)
        scores, ids = top_k_routes(logits, config.num_experts_per_tok)
        routed = _routed_bank_moe(value, weights, ids, scores)
        shared = _shared_expert(value, weights, config, prefix=prefix)
        return F.tensors.cast(F.math.add(routed, shared), value.type.dtype, name=f"{prefix}_moe_output")
    tokens = _fixed_tokens(value)
    if tokens is not None and tokens > 1:
        logits = _router_logits(value, weights, prefix=prefix)
        shared = _shared_expert(value, weights, config, prefix=prefix)

        def row(tensor, t):
            return F.tensors.slice(tensor, starts=(t,), ends=(t + 1,), axes=(0,))

        routed = _routed_banks(value, weights, config, logits, prefix=prefix)
        if routed is None:
            routed = F.tensors.concat(*(
                _packed_moe(row(value, t), weights, config, prefix=f"{prefix}_t{t}", logits=row(logits, t),
                            shared=False)
                for t in range(tokens)), axis=0, name=f"{prefix}_routed")
        return F.tensors.cast(F.math.add(routed, shared), value.type.dtype, name=f"{prefix}_moe_output")
    return _packed_moe(value, weights, config, prefix=prefix)


def _routed_banks(value, weights, config, logits, *, prefix):
    """Every token's routed experts as one gate/up and one down call, or None when the banks do not fit."""
    from flagmega.importer.models.qwen4_moe.decoder import PREFILL_MIN_TOKENS, _fixed_tokens
    from flagmega.ir.ops.nn.moe.group_routes import GroupRoutes
    from flagmega.ir.ops.nn.moe.routed_bank_down import ACTIVATION_QUANTIZATION as DOWN_MODES
    from flagmega.ir.ops.nn.moe.routed_bank_gate_up import ACTIVATION_QUANTIZATION as GATE_MODES

    tokens, count = _fixed_tokens(value), config.num_experts_per_tok
    gate, up, down = (weights[f"mlp.experts.{part}_proj"] for part in ("gate", "up", "down"))
    encoding = gate.metadata.get("gguf_encoding")
    if (tokens is None or value.type.dtype != DType.FLOAT32 or encoding not in GATE_MODES or encoding not in DOWN_MODES
            or any(bank.metadata.get("gguf_encoding") != encoding or bank.type.rank != 3 for bank in (up, down))):
        return None
    scores, ids = top_k_routes(logits, count)
    scores = F.tensors.reshape(scores, (1, tokens * count), name=f"{prefix}_route_weights")
    ids = F.tensors.reshape(ids, (1, tokens * count), name=f"{prefix}_route_ids")
    if encoding == "Q4_0X8" and tokens >= PREFILL_MIN_TOKENS:
        rows = 128 if tokens >= 2048 else 64
        groups = GroupRoutes.construct(ids, experts=gate.type.shape[0].fixed_value, rows=rows,
                                       name=f"{prefix}_route_groups")
        hidden = F.nn.routed_bank_gate_up(F.tensors.cast(value, DType.FLOAT16), groups, gate, up,
                                          weight_encoding=encoding, activation_quantization="fp16_operands",
                                          tokens=tokens, group_rows=rows, name=f"{prefix}_routed_gate_up")
        routed = F.nn.routed_bank_down(hidden, groups, down, scores, weight_encoding=encoding,
                                       activation_quantization="fp16_operands", tokens=tokens, per_route=True,
                                       group_rows=rows, name=f"{prefix}_routed_rows")
        rows_tensor = F.tensors.reshape(routed, (tokens, count, routed.type.shape[-1].value))
        return F.math.reduce_sum(rows_tensor, axes=(1,), keep_dims=False, name=f"{prefix}_routed")
    hidden = F.nn.routed_bank_gate_up(value, ids, gate, up, weight_encoding=encoding,
                                      activation_quantization=GATE_MODES[encoding], tokens=tokens,
                                      name=f"{prefix}_routed_gate_up")
    return F.nn.routed_bank_down(hidden, ids, down, scores, weight_encoding=encoding,
                                 activation_quantization=DOWN_MODES[encoding], tokens=tokens,
                                 name=f"{prefix}_routed")


def _router_logits(value, weights, *, prefix):
    from flagmega.importer.models.qwen4_moe.decoder import linear

    return linear(value, weights["mlp.gate.weight"], output_dtype="float32", name=f"{prefix}_router_logits",
                  float_activation=weights["mlp.gate.weight"].metadata.get("gguf_encoding") == "Q4_0X8")


def _shared_expert(value, weights, config, *, prefix):
    from flagmega.importer.models.qwen4_moe.decoder import linear

    shared_gate_weight = weights["mlp.shared_expert_gate.weight"]
    if shared_gate_weight.type.rank == 1:
        shared_gate_weight = F.tensors.reshape(shared_gate_weight, (1, config.hidden_size))
    shared_gate = F.math.sigmoid(linear(value, shared_gate_weight, output_dtype="float32"))
    return dense_shared_expert(F.tensors.cast(value, "float32"), weights, shared_gate, prefix=prefix)


def _packed_moe(value, weights, config, *, prefix, logits=None, shared=True):
    if logits is None:
        logits = _router_logits(value, weights, prefix=prefix)
    scores, ids = top_k_routes(logits, config.num_experts_per_tok)
    result = _gathered_expert_moe(value, weights, ids, scores, config)
    if not shared:
        return result
    shared_output = _shared_expert(value, weights, config, prefix=prefix)
    return F.tensors.cast(F.math.add(result, shared_output), value.type.dtype, name=f"{prefix}_moe_output")


def _routed_bank_moe(value, weights, ids, scores):
    from flagmega.importer.models.qwen4_moe.decoder import _gguf_activation_quantization

    gate, up, down = (weights[f"mlp.experts.{part}_proj"] for part in ("gate", "up", "down"))
    encoding = gate.metadata["gguf_encoding"]
    if up.metadata["gguf_encoding"] != encoding:
        from flagmega.errors import ImporterError

        raise ImporterError("Qwen4 routed gate and up banks must share a GGUF encoding.")
    gate_mode = gate.metadata.get("gguf_activation_quantization",
                                  _gguf_activation_quantization(encoding, default="none"))
    hidden = F.nn.routed_bank_gate_up(value, ids, gate, up, weight_encoding=encoding,
                                      activation_quantization=gate_mode)
    encoding = down.metadata["gguf_encoding"]
    down_mode = down.metadata.get("gguf_activation_quantization",
                                  _gguf_activation_quantization(encoding, default="none"))
    return F.nn.routed_bank_down(hidden, ids, down, scores, weight_encoding=encoding,
                                 activation_quantization=down_mode)


def _gathered_expert_moe(value, weights, ids, scores, config):
    from flagmega.importer.models.qwen4_moe.decoder import feature_slice

    count = config.num_experts_per_tok
    banks = {}
    for part in ("gate", "up", "down"):
        weight = weights[f"mlp.experts.{part}_proj"]
        experts, rows, row_bytes = (dim.fixed_value for dim in weight.type.shape)
        banks[part] = (F.tensors.reshape(weight, (experts, rows * row_bytes)), (rows, row_bytes), weight.metadata)

    def expert_linear(activation, part, index):
        from flagmega.importer.models.qwen4_moe.decoder import linear

        bank, shape, metadata = banks[part]
        selected = F.nn.embedding(index, bank)
        matrix = F.tensors.reshape(selected, shape, metadata=metadata)
        return linear(activation, matrix, output_dtype="float32")

    routed = []
    for route in range(count):
        index = F.tensors.reshape(feature_slice(ids, route, route + 1), (1,))
        gate = F.math.silu(expert_linear(value, "gate", index))
        up = expert_linear(value, "up", index)
        down = expert_linear(F.math.mul(gate, up), "down", index)
        score = F.tensors.broadcast_to(feature_slice(scores, route, route + 1), shape=(1, config.hidden_size))
        routed.append(F.math.mul(down, score))
    result = routed[0]
    for contribution in routed[1:]:
        result = F.math.add(result, contribution)
    return result


def nvfp4_route_plan(value, router, config, bank, roots, layer, *, fp32_router=False):
    from flagmega.importer.models.qwen4_moe.decoder import linear

    layout = bank.nvfp4
    tokens = value.type.shape[0]
    grouped = not tokens.is_fixed or tokens.fixed_value > 1
    if fp32_router and grouped and router.type.dtype == DType.BFLOAT16:
        logits = F.nn.fp32_router_logits(F.tensors.cast(value, DType.FLOAT32), router)
    elif grouped:
        dtype = DType.FLOAT32 if fp32_router else value.type.dtype
        logits = dense_linear(F.tensors.cast(value, dtype), F.tensors.cast(router, dtype), output_dtype="float32")
    elif fp32_router:
        if router.type.dtype not in (DType.BFLOAT16, DType.FLOAT32):
            router = F.tensors.cast(router, DType.FLOAT32)
        logits = F.nn.fp32_router_logits(value, router)
    else:
        logits = linear(value, router, output_dtype="float32")
    scores, ids = top_k_routes(
        logits, config.num_experts_per_tok, index_dtype="int32",
        score_shape=(tokens if grouped else 1, layout.top_k),
    )
    resident, cold, descriptors, offsets = (roots[name] for name in
                                            ("resident_base", "cold_mapped_base", "layer_desc", "expert_offsets"))
    if grouped:
        return (resident, cold, descriptors, offsets, ids), scores
    stage = F.nn.routed_experts_gather(
        cold, descriptors, offsets, ids, layer_id=layer, stage_slot_bytes=layout.slot_bytes,
        hidden_dim=layout.hidden_dim, intermediate_dim=layout.intermediate_dim,
        gate_weight_encoding="NVFP4", down_weight_encoding="NVFP4",
    )
    return (resident, stage, descriptors, offsets, ids), scores


def nvfp4_route_apply(value, plan, layout, layer, *, preactivated=False):
    common, scores = plan
    tokens = value.type.shape[0]
    if not tokens.is_fixed or tokens.fixed_value > 1:
        layer_binding = {"layer_id": layer} if isinstance(layer, int) else {"layer_index": layer}
        return F.nn.routed_experts_nvfp4_grouped(
            *common, scores, F.tensors.cast(value, "float32"),
            intermediate_dim=layout.intermediate_dim, preactivated=preactivated, **layer_binding,
        )
    gate_up = F.nn.routed_experts_nvfp4_gate_up(
        *common, F.tensors.cast(value, "float32"), layer_id=layer, intermediate_dim=layout.intermediate_dim,
        preactivated=preactivated,
    )
    down = F.nn.routed_experts_nvfp4_down(*common, gate_up, layer_id=layer, hidden_dim=layout.hidden_dim)
    return F.nn.routed_experts_combine(down, scores)


def dense_shared_expert(value, weights, shared_gate, *, prefix):
    from flagmega.importer.models.qwen4_moe.decoder import feature_slice, int8_block_k, linear

    if "mlp.shared_expert.gate_up_proj.weight" in weights:
        weight = weights["mlp.shared_expert.gate_up_proj.weight"]
        name = f"{prefix}_shared_gate_up"
        if value.type.dtype == DType.FLOAT32 and isinstance(weight, tuple) and weight[1].type.dtype == DType.FLOAT16:
            activated = F.math.block_scaled_matmul(
                value, *weight, weight_block_n=1, weight_block_k=int8_block_k(*weight),
                activation_quantization="none", paired_swiglu=True, name=name)
        elif not isinstance(weight, tuple) and weight.metadata.get("gguf_encoding") == "Q6_K":
            activated = linear(value, weight, name=name, paired_swiglu=True)
        else:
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
