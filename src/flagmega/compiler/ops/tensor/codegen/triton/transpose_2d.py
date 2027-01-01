# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selection and binding for Ascend C220 2D tiled transpose."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _pointer
from flagmega.errors import CodegenError
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of


def propose_c220_transpose_2d(node, context, implementations):
    """Select the tiled 2D transpose for narrow-by-wide last-two-axis permutes."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal

    transpose_2d = next((impl for impl in implementations if impl.id == "tir.permute.c220_transpose_2d"), None)
    if transpose_2d is None:
        return None, implementations
    source_tensor = tensor_of(context.module.node_map[node.inputs[0]].type)
    result_tensor = tensor_of(node.type)
    axes = tuple(normalize_axis(axis, source_tensor.rank) for axis in node.attrs["axes"])
    is_last2_swap = (
        (source_tensor.rank == 2 and axes == (1, 0))
        or (source_tensor.rank == 3 and source_tensor.shape[0].value == 1 and axes == (0, 2, 1))
    )
    if (
        is_last2_swap
        and all(dim.is_fixed for dim in source_tensor.shape)
        and getattr(source_tensor.dtype, "lane_count", 1) == 1
        and getattr(result_tensor.dtype, "lane_count", 1) == 1
    ):
        src_rows = source_tensor.shape[-2].fixed_value
        src_cols = source_tensor.shape[-1].fixed_value
        if min(src_rows, src_cols) <= 16 and max(src_rows, src_cols) >= 256:
            candidate = context.configure_implementation(transpose_2d)
            return TritonCandidateProposal((candidate,), candidate.id), implementations
    return None, tuple(impl for impl in implementations if impl.id != transpose_2d.id)


def bind_c220_transpose_2d(raw, source, result, input_abi, output_abi):
    """Encode launch geometry and dimensions for Ascend 2D transpose."""
    src_shape = tuple(input_abi["local_capacity_shape"])
    res_shape = tuple(output_abi["local_capacity_shape"])
    src_strides = tuple(input_abi["scalar_storage_strides"])
    res_strides = tuple(output_abi["scalar_storage_strides"])
    src_rows, src_cols = src_shape[-2], src_shape[-1]
    if (
        src_strides[-1] != 1 or src_strides[-2] != src_cols
        or res_strides[-1] != 1 or res_strides[-2] != src_rows
        or res_shape[-2:] != (src_cols, src_rows)
    ):
        raise CodegenError("Ascend 2D transpose requires contiguous last-two dimensions.")
    small_dim = min(src_rows, src_cols)
    tile_large = int(raw["parameters"]["tile_large"])
    vector_cores = int(raw["parameters"]["vector_cores"])
    warps = int(raw["parameters"]["compute_num_warps"])
    cores = min(vector_cores, -(-max(src_rows, src_cols) // tile_large))
    return {
        "source": _pointer(source),
        "result": _pointer(result),
        "src_rows": src_rows,
        "src_cols": src_cols,
        "tile_large": tile_large,
        "small_pad": max(16, 1 << (small_dim - 1).bit_length()),
        "row_is_small": src_rows <= src_cols,
        "native_phases": (("transpose", (cores, 1, 1), warps, None),),
    }
