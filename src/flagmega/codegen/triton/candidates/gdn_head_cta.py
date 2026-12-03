# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 decode-one recurrence with one CTA per value head."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DistributedType, DType, RefType, TensorType, TupleType, VectorType
from flagmega.ir.distributed_inference import tensor_of


OPT_IN = "gdn_recurrent_head_cta"
VALUE_HEADS = 32
HEAD_DIM = 128
OWNER_EXTENT = VALUE_HEADS * HEAD_DIM
SM120_IMPLEMENTATION = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm120_v1",
    "gdn_recurrent",
    "persistent",
    {"tile_state": (128, 4), "projection_tile": 128, "num_warps": 4},
    {"architecture": "sm120"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)

# The convolution leaf passes through the call's existing state alias.
VIEWS = {
    "recurrent": (VectorType(DType.FLOAT32, (4,)), (1, VALUE_HEADS, HEAD_DIM, HEAD_DIM // 4)),
    "qkv": (DType.BFLOAT16, (1, 8192)),
    "z": (DType.BFLOAT16, (1, OWNER_EXTENT)),
    "projection_input": (DType.BFLOAT16, (1, 2048)),
    "b_weight": (DType.FLOAT32, (VALUE_HEADS, 2048)),
    "a_weight": (DType.FLOAT32, (VALUE_HEADS, 2048)),
    "a_log": (DType.FLOAT32, (VALUE_HEADS,)),
    "dt_bias": (DType.FLOAT32, (VALUE_HEADS,)),
    "norm_weight": (DType.FLOAT32, (HEAD_DIM,)),
    "result": (DType.BFLOAT16, (1, OWNER_EXTENT)),
    "core_scratch": (DType.FLOAT32, (VALUE_HEADS, HEAD_DIM)),
}


def matches_arithmetic(attrs):
    required = {
        "num_key_heads": 16, "num_value_heads": VALUE_HEADS,
        "key_head_dim": HEAD_DIM, "value_head_dim": HEAD_DIM,
        "value_head_order": "tiled", "epsilon": 9.999999974752427e-07,
    }
    defaults = {
        "qk_norm_mode": "clamp", "qk_norm_epsilon": 1e-12,
        "round_normalized_qk": False, "round_beta": True, "round_core": False,
        "gate_math_mode": "accurate", "norm_math_mode": "fast",
        "b_weight_encoding": None, "a_weight_encoding": None, "phase_plan": None,
    }
    return (all(attrs.get(name) == value for name, value in required.items())
            and all(attrs.get(name, value) == value for name, value in defaults.items()))


def _matches_tensor(value, view):
    dtype, shape = VIEWS[view]
    tensor = tensor_of(value) if isinstance(value, (TensorType, DistributedType)) else None
    return (tensor is not None and tensor.dtype == dtype and len(tensor.shape) == len(shape)
            and all(dim.is_fixed and dim.fixed_value == extent for dim, extent in zip(tensor.shape, shape)))


def applicable(node, context):
    if (context.codegen_backend != "triton" or context.module.metadata.get("floating_point_contract") != "strict"
            or not matches_arithmetic(node.attrs) or not isinstance(node.type, TupleType)):
        return False
    output, _ = node.type.fields
    if (not isinstance(output, DistributedType) or output.partial is not None or output.exclusive is not None
            or output.placement.hierarchy != (1,) or output.placement.hierarchy_levels != "b"
            or not _matches_tensor(output, "result")):
        return False
    state, *inputs = (context.module.node_map[value].type for value in node.inputs)
    return (isinstance(state, RefType) and _matches_tensor(dict(state.fields).get("recurrent"), "recurrent")
            and all(_matches_tensor(typ, name) for typ, name in zip(inputs, tuple(VIEWS)[1:-2], strict=True)))
