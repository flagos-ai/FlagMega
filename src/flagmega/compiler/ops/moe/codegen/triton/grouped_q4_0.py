# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selection and call-ABI encoding for native block-vectorized Q4_0 grouped matmul."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    is_portable_variant,
    select_scheduled_implementation,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _buffer,
    _pointer,
    _static_shape,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, QuantizedTensorType, TensorLayout
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of

_SUPPORTED_DTYPES = frozenset({DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16})
_Q4_0_BLOCK_ELEMENTS = 32
_Q4_0_BLOCK_BYTES = 18
_MIN_TILE_N = 4
_MIN_BLOCKS = 2
_MAX_I32_TASKS = 2**31 - 1


def _vector_core_count(target, hardware) -> int:
    capability = getattr(target, "capability", None)
    if capability is None:
        capability = getattr(getattr(target, "machine", None), "capability", None)
    cores = getattr(capability, "vector_core_num", None)
    if isinstance(cores, int) and cores > 0:
        return cores
    compute = getattr(hardware, "compute", None)
    count = int(getattr(compute, "count", 1) or 1)
    return max(1, count * 2)


def _is_single_owner_broadcast(value_type) -> bool:
    if isinstance(value_type, QuantizedTensorType):
        return value_type.placement is None or all(size == 1 for size in value_type.placement.hierarchy)
    if not isinstance(value_type, DistributedType):
        return True
    return all_broadcast(value_type) and all(size == 1 for size in value_type.placement.hierarchy)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _prev_power_of_two(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def _has_identity_storage_coords(abi) -> bool:
    coords = abi.get("storage_coordinate_expressions")
    if coords is None:
        return True
    expected = tuple(f"local_coord_{axis}" for axis in range(len(abi["local_capacity_shape"])))
    return tuple(coords) == expected


def select_grouped_q4_0_variant(node, context, params):
    """Select a scheduled native GGUF Q4_0 grouped-matmul implementation if legal."""
    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    if (
        params.get("indirect_bank")
        or params.get("encoding") != "q4_0"
        or params.get("scale_block") is not None
        or params.get("dequant_dtype") is not None
        or float(params.get("global_scale", 1.0)) != 1.0
        or params.get("tensor_scale")
    ):
        return None
    if int(params.get("experts", 0) or 0) < 1:
        return None
    weights_node = context.module.node_map[node.inputs[1]]
    if weights_node.op != "tensors.quantize" or not weights_node.inputs:
        return None
    raw_weight_type = context.module.node_map[weights_node.inputs[0]].type
    source_type = context.module.node_map[node.inputs[0]].type
    weights_type = weights_node.type
    indices_type = context.module.node_map[node.inputs[2]].type
    output_type = node.type
    if not all(
        _is_single_owner_broadcast(t)
        for t in (source_type, weights_type, raw_weight_type, indices_type, output_type)
    ):
        return None
    source = tensor_of(source_type)
    raw_weight = tensor_of(raw_weight_type)
    output = tensor_of(output_type)
    indices = tensor_of(indices_type)
    tokens = source.shape[0]
    if tokens.is_fixed:
        if tokens.fixed_value <= 0:
            return None
        m_max = tokens.fixed_value
    elif tokens.maximum is not None and tokens.maximum > 0:
        m_max = tokens.maximum
    else:
        return None
    routes_dim, width_dim, k_dim = indices.shape[1], output.shape[2], source.shape[-1]
    if not (routes_dim.is_fixed and width_dim.is_fixed and k_dim.is_fixed):
        return None
    routes, width, k = routes_dim.fixed_value, width_dim.fixed_value, k_dim.fixed_value
    if (
        k < _Q4_0_BLOCK_ELEMENTS * _MIN_BLOCKS
        or k % _Q4_0_BLOCK_ELEMENTS != 0
        or width < _MIN_TILE_N
        or routes < 1
    ):
        return None
    if (
        source.dtype not in _SUPPORTED_DTYPES
        or output.dtype not in _SUPPORTED_DTYPES
        or source.layout != TensorLayout()
        or raw_weight.layout != TensorLayout()
        or output.layout != TensorLayout()
        or indices.layout != TensorLayout()
    ):
        return None
    candidates = context.implementations("grouped_matmul", node=node)
    problem = ScheduleProblem(
        "grouped_matmul", m=m_max, n=width, k=k, dtype=source.dtype, weight_encoding="q4_0",
    )
    impl, rule = select_scheduled_implementation(
        hardware,
        candidates,
        problem,
        predicate=lambda c: c.contract.get("kernel_scheme") == "ascend_grouped_q4_0",
        allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None

    k_blocks = k // _Q4_0_BLOCK_ELEMENTS
    tile_n = min(int(rule.candidate.tile_n), _prev_power_of_two(width))
    # Largest power-of-2 divisor of k_blocks guarantees K_BLOCKS % BLOCKS == 0
    # for all K multiples of 64 (including non-power-of-2 K like 192/384/3072/7168).
    blocks = min(int(rule.candidate.tile_k) // _Q4_0_BLOCK_ELEMENTS, k_blocks & -k_blocks)
    if (
        tile_n < _MIN_TILE_N
        or blocks < _MIN_BLOCKS
        or k_blocks % blocks != 0
        or not (_is_power_of_two(tile_n) and _is_power_of_two(blocks))
    ):
        return None
    n_tiles = -(-width // tile_n)
    max_tasks = m_max * routes * n_tiles
    if max_tasks > _MAX_I32_TASKS:
        return None
    cores = _vector_core_count(context.target, hardware)
    sched_work = min(cores, max(1, max_tasks))
    bound = {
        **params,
        "kernel_scheme": "ascend_grouped_q4_0",
        "tile_n": tile_n,
        "blocks": blocks,
        "tile_k": blocks * _Q4_0_BLOCK_ELEMENTS,
        "num_stages": max(1, int(rule.candidate.num_stages)),
        "compute_num_warps": max(1, int(rule.candidate.num_warps)),
    }
    return impl, sched_work, bound


def propose_grouped_q4_0(node, context, params):
    """Return a TritonCandidateProposal when a native Q4_0 grouped kernel applies."""
    selected = select_grouped_q4_0_variant(node, context, params)
    if selected is None:
        return None
    impl, sched_work, sched_params = selected
    return propose_ragged(
        node, context, "grouped_matmul", sched_work,
        implementations=(impl,), semantic_parameters=sched_params,
    )


def encode_grouped_q4_0_call(raw) -> dict[str, object]:
    """Encode buffer pointers, strides, and tile parameters for grouped_q4_0_kernel."""
    source = _buffer(raw, "inputs", "value")
    weights = _buffer(raw, "inputs", "weights")
    indices = _buffer(raw, "inputs", "expert_indices")
    result = _buffer(raw, "outputs", "result")
    params = raw["parameters"]

    src_abi = source["abi"]
    w_abi = weights["abi"]
    idx_abi = indices["abi"]
    out_abi = result["abi"]
    if any(abi.get("scalar_lane_count", 1) != 1 for abi in (src_abi, w_abi, idx_abi, out_abi)):
        raise CodegenError("Grouped Q4_0 matmul requires scalar-packed operand buffers.")
    for abi in (src_abi, w_abi, idx_abi, out_abi):
        if _static_shape(abi, "local_capacity_shape") != _static_shape(abi, "logical_shape"):
            raise CodegenError("Grouped Q4_0 matmul requires complete unsharded operand buffers.")
        if not _has_identity_storage_coords(abi):
            raise CodegenError("Grouped Q4_0 matmul requires identity local storage coordinates.")

    _, routes, width = _static_shape(out_abi, "local_capacity_shape")
    src_shape = _static_shape(src_abi, "local_capacity_shape")
    k = src_shape[-1]
    if k < _Q4_0_BLOCK_ELEMENTS or k % _Q4_0_BLOCK_ELEMENTS != 0:
        raise CodegenError("Grouped Q4_0 matmul requires K to be a positive multiple of 32.")

    row_bytes = (k // _Q4_0_BLOCK_ELEMENTS) * _Q4_0_BLOCK_BYTES
    expected_w_strides = (width * row_bytes, row_bytes, 1)
    src_strides = tuple(int(s) for s in src_abi["scalar_storage_strides"])
    w_strides = tuple(int(s) for s in w_abi["scalar_storage_strides"])
    idx_strides = tuple(int(s) for s in idx_abi["scalar_storage_strides"])
    out_strides = tuple(int(s) for s in out_abi["scalar_storage_strides"])
    if (
        w_abi["scalar_dtype"] != "uint8"
        or w_strides != expected_w_strides
        or src_strides[-1] != 1
        or out_strides[-1] != 1
    ):
        raise CodegenError(
            "Grouped Q4_0 matmul requires contiguous row-major GGUF Q4_0 weights and last-axis operands."
        )

    k_blocks = k // _Q4_0_BLOCK_ELEMENTS
    tile_n = int(params["tile_n"])
    blocks = int(params["blocks"])
    if width < tile_n or k_blocks < blocks or k_blocks % blocks != 0:
        raise CodegenError("Grouped Q4_0 matmul requires width >= tile_n and (K // 32) divisible by blocks.")

    source_is_3d = len(src_shape) == 3
    return {
        "source_ptr": _pointer(source),
        "weight_ptr": _pointer(weights),
        "indices_ptr": _pointer(indices),
        "output_ptr": _pointer(result),
        "tokens": emit_active_extent(out_abi, 0),
        "experts": int(params["experts"]),
        "routes": routes,
        "width": width,
        "k": k,
        "tile_n": tile_n,
        "blocks": blocks,
        "num_stages": int(params.get("num_stages", 1)),
        "source_is_3d": source_is_3d,
        "source_tok_stride": src_strides[0],
        "source_route_stride": src_strides[1] if source_is_3d else 0,
        "idx_tok_stride": idx_strides[0],
        "idx_route_stride": idx_strides[1],
        "out_tok_stride": out_strides[0],
        "out_route_stride": out_strides[1],
        "output_dtype": _triton_dtype(str(out_abi["scalar_dtype"])),
    }


__all__ = ["encode_grouped_q4_0_call", "propose_grouped_q4_0", "select_grouped_q4_0_variant"]
