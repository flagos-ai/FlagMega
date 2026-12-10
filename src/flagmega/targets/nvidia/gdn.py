# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Masked owner-row state prefetch profiles for recurrent GDN."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DType, RefType, T, TensorType, TupleType, VectorType, logical_type, tensor_type


SM90_DIRECT32 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_direct32_v1", "gdn_recurrent", "whole_head_sm90_direct32",
    {"tile_state": (128, 128), "projection_tile": 256, "num_warps": 8},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True, "tasks_per_owner": 32,
           "launch_geometry": {"maxnreg": (96, 112, 128, 168, 255)}},
)
SM90_DIRECT128 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_direct128_v1", "gdn_recurrent", "whole_head_sm90_direct128",
    {"tile_state": (128, 32), "projection_tile": 256, "num_warps": 4},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True, "tasks_per_owner": 128,
           "launch_geometry": {"maxnreg": (64, 96, 128)}},
)
SM90_DIRECT_V3 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_direct256_w4_v3", "gdn_recurrent", "whole_head_sm90_direct256_w4_v3",
    {"tile_state": (128, 16), "projection_tile": 256, "num_warps": 4},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True, "tasks_per_owner": 256,
           "launch_geometry": {"maxnreg": (96,)}},
)
SM90_DIRECT_IMPLEMENTATIONS = (SM90_DIRECT_V3, SM90_DIRECT32, SM90_DIRECT128)

SM90_PHASED_V4 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_phased_v4", "gdn_recurrent", "whole_head_sm90_phased_v4",
    {"tile_state": (128, 4), "projection_tile": 128, "num_warps": 1,
     "prep_grid": 96, "prep_warps": 4, "state_eviction_policy": "evict_last"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True, "phased_whole_head": True, "tasks_per_owner": 1024,
           "launch_geometry": {"maxnreg": (24, 32, 40)}},
)
SM90_PHASED_V5 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_phased_v5", "gdn_recurrent", "whole_head_sm90_phased_v5",
    {"tile_state": (128, 8), "projection_tile": 128, "num_warps": 4,
     "prep_grid": 96, "prep_warps": 4, "state_load_modifier": ".L2::256B", "state_store_modifier": ".cs"},
    facts={**SM90_PHASED_V4.facts, "tasks_per_owner": 512, "launch_geometry": {"maxnreg": (32,)}},
)
SM90_PHASED_IMPLEMENTATIONS = (SM90_PHASED_V4, SM90_PHASED_V5)
SM90_WHOLE_HEAD_IMPLEMENTATIONS = (*SM90_DIRECT_IMPLEMENTATIONS, *SM90_PHASED_IMPLEMENTATIONS)

SM90_DIRECT_VIEWS = {
    "recurrent": (VectorType(DType.FLOAT32, (4,)), (1, 32, 128, 32)),
    "qkv": (DType.FLOAT32, (1, 8192)),
    "z": (DType.FLOAT32, (1, 4096)),
    "projection_input": (DType.FLOAT32, (1, 2048)),
    "b_weight": (DType.UINT8, (32, 1088)),
    "a_weight": (DType.UINT8, (32, 1088)),
    "a_log": (DType.FLOAT32, (32,)),
    "dt_bias": (DType.FLOAT32, (32,)),
    "norm_weight": (DType.FLOAT32, (128,)),
    "result": (DType.FLOAT32, (1, 4096)),
    "core_scratch": (DType.FLOAT32, (32, 128)),
    "partial_ss": (DType.FLOAT32, (32, 4)),
    "head_arrival_counter": (DType.INT32, (32,)),
}
SM90_PHASED_SCRATCH = {
    "core_scratch": (DType.FLOAT32, (32, 128)),
    "qk_norm_scratch": (DType.FLOAT32, (32, 128)),
    "gate_scratch": (DType.FLOAT32, (2, 32)),
}


def matches_sm90_direct_arithmetic(attrs):
    required = {
        "qk_norm_mode": "add", "b_weight_encoding": "IQ4_XS", "a_weight_encoding": "IQ4_XS",
        "packed_projection_q8_1": True, "round_beta": False, "output_gate": "sigmoid",
        "value_head_order": "tiled", "norm_math_mode": "accurate",
    }
    defaults = {
        "round_normalized_qk": False, "round_core": False, "gate_math_mode": "accurate",
        "phase_plan": None,
    }
    return (all(attrs.get(name) == value for name, value in required.items())
            and all(attrs.get(name, value) == value for name, value in defaults.items()))


def matches_sm90_direct(node, module):
    if (node.op != "nn.gdn_recurrent_core" or not isinstance(node.type, TupleType)
            or not matches_sm90_direct_arithmetic(node.attrs)):
        return False
    state, *inputs = (logical_type(module.node_map[value].type) for value in node.inputs)
    if not isinstance(state, RefType) or len(inputs) != 8:
        return False
    projection = inputs[2]
    if not isinstance(projection, TensorType) or projection.rank != 2 or not projection.shape[1].is_fixed:
        return False
    k = projection.shape[1].fixed_value
    if k < 256 or k % 256:
        return False
    attrs = node.attrs
    key_heads, value_heads = attrs["num_key_heads"], attrs["num_value_heads"]
    key_dim, value_dim = attrs["key_head_dim"], attrs["value_head_dim"]
    lanes = 4
    if value_dim % lanes:
        return False
    from flagmega.codegen.triton.formats import require_block_format_trait

    row_bytes = require_block_format_trait(attrs["b_weight_encoding"]).row_bytes(k)
    output_width = value_heads * value_dim
    views = (logical_type(dict(state.fields)["recurrent"]), *inputs, logical_type(node.type.fields[0]))
    expected = (
        (VectorType(DType.FLOAT32, (lanes,)), (1, value_heads, key_dim, value_dim // lanes)),
        (DType.FLOAT32, (1, 2 * key_heads * key_dim + output_width)),
        (DType.FLOAT32, (1, output_width)),
        (DType.FLOAT32, (1, k)),
        (DType.UINT8, (value_heads, row_bytes)),
        (DType.UINT8, (value_heads, row_bytes)),
        (DType.FLOAT32, (value_heads,)),
        (DType.FLOAT32, (value_heads,)),
        (DType.FLOAT32, (value_dim,)),
        (DType.FLOAT32, (1, output_width)),
    )
    return all(value == tensor_type(dtype, shape) for value, (dtype, shape) in zip(views, expected, strict=True))


def matches_sm90_direct_kernel(node, module):
    """The tuned direct emitters still use their original static storage geometry."""
    if not matches_sm90_direct(node, module):
        return False
    state, *inputs = (logical_type(module.node_map[value].type) for value in node.inputs)
    views = (logical_type(dict(state.fields)["recurrent"]), *inputs, logical_type(node.type.fields[0]))
    return all(value == tensor_type(dtype, shape)
               for value, (dtype, shape) in zip(views, tuple(SM90_DIRECT_VIEWS.values())[:10], strict=True))


from . import _legacy_gdn_reference


def __getattr__(name):
    if name in _legacy_gdn_reference.LEGACY_EXPORTS:
        return getattr(_legacy_gdn_reference, name)
    raise AttributeError(name)


def gdn_state_pipeline_implementations():
    for columns in (32, 64, 128, 256, 512):
        for rows in (4, 16, 32):
            partition = T.inplace_transfer_partition(("recurrent",), 3, 0, 1, rows)
            yield TritonImplementation(
                f"tir.gdn_recurrent.state_smem_pipeline_k{columns}_v{rows}",
                "gdn_recurrent", "state_smem_pipeline",
                {"tile_state": (columns, rows), "projection_tile": 128, "num_stages": 2,
                 "consumer_warps": 8, "producer_warps": 1, "producer_registers": 24},
                {"owner_row_state_snapshot": True, "required_activation_dtype": "bfloat16"},
                ("cooperative_grid", "grid_sync", "async_copy", "warp_specialize"),
                {"internal_grid_barriers": 1},
                (T.shared_workspace_descriptor("state_stage", tensor_type("float32", (2, rows, columns)), 16),),
                T.transfer_pipeline_contract((T.transfer_pipeline_channel(
                    "state", (0,), (0,), 16, inplace_partition=partition),), capacity=2),
            )


def gdn_large_key_implementations():
    for columns in (256, 512):
        yield TritonImplementation(
            f"tir.gdn_recurrent.persistent_k{columns}", "gdn_recurrent", "persistent",
            {"tile_state": (columns, 4), "projection_tile": 128},
            requires=("cooperative_grid", "grid_sync"), facts={"internal_grid_barriers": 1},
        )


def gdn_scalar_head_gate_implementations():
    """Optional CPP scalar-ordered gate publication; never an ordinary default."""
    yield TritonImplementation(
        "tir.gdn_recurrent.persistent_scalar_head_gates_v1", "gdn_recurrent", "persistent",
        {"tile_state": (128, 4), "projection_tile": 128, "head_gate_cache": True,
         "head_cache_slots": 2, "projection_order": "ascending_scalar_C1",
         "cache_contents": ("beta", "decay"), "cache_epoch": "per_GDN_invocation",
         "num_warps": 4},
        {"scalar_head_gates": True, "required_codegen_backend": "cpp"},
        ("cooperative_grid", "grid_sync"),
        {"internal_grid_barriers": 1, "internal_cta_barriers": 1,
         "required_codegen_backend": "cpp"},
        (T.shared_workspace_descriptor("head_gates", tensor_type("float32", (2, 2)), 16),),
    )


def gdn_sm120_implementations():
    facts = {
        "required_codegen_backend": "triton",
        "internal_grid_barriers": 0,
        "launch_geometry": {"num_warps": (2, 4, 8), "maxnreg": (48, 64, 80)},
    }
    yield TritonImplementation(
        "tir.gdn_convolution.sm120_conv_l2", "gdn_convolution", "sm120_conv_l2",
        {"tile_channels": 128, "num_warps": 4, "maxnreg": 64}, facts=facts,
    )
    for rows in (16, 8):
        yield TritonImplementation(
            f"tir.gdn_recurrent.sm120_v4_split_v{rows}", "gdn_recurrent", "sm120_v4_split",
            {"tile_state": (128, rows), "projection_tile": 128, "num_warps": 2, "maxnreg": 80},
            facts=facts,
        )


__all__ = ["gdn_state_pipeline_implementations", "gdn_large_key_implementations",
           "gdn_scalar_head_gate_implementations", "gdn_sm120_implementations", *_legacy_gdn_reference.LEGACY_EXPORTS]
