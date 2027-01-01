# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering for fused RMSNorm + dense LM-head + FP32 logits + argmax."""

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (
    register_workspace_calculator,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _flattened_buffers
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.errors import CodegenError
from flagmega.ir import DType, Node, TupleType, logical_type

_FAMILY = "dense_rms_logits_argmax"


@register_fused_region_provider("rms_dense_logits_argmax")
def propose_rms_dense_logits_argmax(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    impls = context.implementations(_FAMILY, node=node)
    if not impls or not isinstance(node.type, TupleType) or len(node.type.fields) != 2:
        return None
    logits_t = logical_type(node.type.fields[0])
    hidden_t = logical_type(context.module.node_map[node.inputs[0]].type)
    vocab = logits_t.shape[1].fixed_value
    k = hidden_t.shape[1].fixed_value
    impl = impls[0]
    tile_n = int(impl.parameters["tile_n"])
    block_k = int(impl.parameters["block_k"])
    if vocab % tile_n != 0 or k % block_k != 0:
        return None
    tiles = vocab // tile_n
    grid_p = min(tiles, int(impl.parameters.get("max_ctas", 764)))
    params = {
        "vocab": vocab,
        "k": k,
        "tile_n": tile_n,
        "block_k": block_k,
        "compute_num_warps": int(impl.parameters["compute_num_warps"]),
        "pdl_weight_preload": int(impl.parameters.get("pdl_weight_preload", 3)),
        "grid_p": grid_p,
    }
    return _proposal((context.configure_implementation(impl, semantic_parameters=params),))


@register_workspace_calculator(_FAMILY)
def _reserve_vocab_argmax_workspaces(*, candidate, workspace, **_):
    grid_p = int(candidate.parameters["grid_p"])
    workspace("vocab_partials", DType.INT32, (2 * grid_p + 2 + 32,), 128, lifetime="persistent_zeroed")


@register_builtin_family_encoder(_FAMILY, category="matmul")
def dense_rms_logits_argmax_call(raw):
    inputs = _flattened_buffers(raw, "inputs")
    outputs = _flattened_buffers(raw, "outputs")
    if len(inputs) != 3 or len(outputs) != 2:
        raise CodegenError("dense_rms_logits_argmax expects (hidden, norm_weight, weight) -> (logits, next_token).")
    hidden, norm_weight, weight = inputs
    logits, next_token = outputs
    params = raw["parameters"]
    attrs = raw["semantic_attrs"]
    vocab = int(params["vocab"])
    k = int(params["k"])
    tile_n = int(params["tile_n"])
    block_k = int(params["block_k"])
    warps = int(params["compute_num_warps"])
    prefetch = int(params["pdl_weight_preload"])
    grid_p = int(params["grid_p"])
    readonly = set(raw.get("readonly_inputs", ()))
    if not (weight["actual"] in readonly and norm_weight["actual"] in readonly):
        raise CodegenError("dense_rms_logits_argmax requires readonly norm and vocabulary weights.")
    for buf, shape, dtype in (
        (hidden, (1, k), "bfloat16"),
        (norm_weight, (k,), "bfloat16"),
        (weight, (vocab, k), "bfloat16"),
        (logits, (1, vocab), "float32"),
        (next_token, (1,), "int32"),
    ):
        abi = buf["abi"]
        if (
            tuple(abi["local_capacity_shape"]) != shape
            or abi.get("scalar_dtype") != dtype
            or abi["scalar_storage_strides"][-1] != 1
            or abi.get("owner_count") != 1
        ):
            raise CodegenError(f"Unsupported layout for dense_rms_logits_argmax operand {buf['actual']!r}.")
    partials = _buffer(raw, "workspaces", "vocab_partials")
    partials_offset = (
        int(partials["abi"]["pool_byte_offset"])
        if partials["abi"].get("storage") == "workspace" and "pool_byte_offset" in partials["abi"]
        else None
    )
    return {
        "x_ptr": _pointer(hidden),
        "norm_weight_ptr": _pointer(norm_weight),
        "weight_ptr": _pointer(weight),
        "logits_ptr": _pointer(logits),
        "next_token_ptr": _pointer(next_token),
        "partials_ptr": _pointer(partials),
        "partials_pool_byte_offset": partials_offset,
        "use_sum_sq": False,
        "vocab": vocab,
        "k": k,
        "tile_n": tile_n,
        "block_k": block_k,
        "num_warps": warps,
        "prefetch": prefetch,
        "grid_p": grid_p,
        "epsilon": repr(float(attrs["epsilon"])),
        "weight_bias": repr(float(attrs.get("weight_bias", 0.0))),
        "round_bf16": bool(attrs.get("round_bf16", True)),
        "handles_pdl": True,
        "native_phases": (
            ("vocab", (grid_p, 1, 1), warps, 80, {"handles_pdl": True, "readonly_pdl_prefetch": True}),
        ),
    }
