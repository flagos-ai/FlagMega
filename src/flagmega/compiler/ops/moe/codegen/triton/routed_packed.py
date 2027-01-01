# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and bind SM90 singleton expert fusions over native packed rows."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _pointer
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import logical_type
from flagmega.ir.types.dim_expr import ceil_div


@register_fused_region_provider("routed_bank_gate_up", "routed_bank_down")
def _propose_routed_packed(node, context, hint):
    family = hint["fusion_kind"]
    impls = context.implementations(family, node=node)
    if not impls:
        return None
    weight = logical_type(context.module.node_map[node.inputs[1]].type)
    experts, rows, width = (dim.fixed_value for dim in weight.shape)
    work = ceil_div(rows, impls[0].parameters["tile_n"])
    if family == "routed_bank_gate_up":
        work *= 8
    return propose_ragged(
        node, context, family, work, implementations=impls[:1],
        semantic_parameters={"experts": experts, "width": rows, "k": width, "encoding": hint["encoding"]},
    )


def _strides(buffer):
    return buffer["abi"]["scalar_storage_strides"]


def _weight_aligned(buffer):
    return buffer["abi"].get("alignment_bytes", 1) % 4 == 0 and all(
        stride % 4 == 0 for stride in _strides(buffer)[:2]
    )


def _bind_projection(raw, source, weight, ids, result):
    parameters = raw["parameters"]
    expert_stride, row_stride, _ = _strides(weight)
    return {
        "source_ptr": _pointer(source), "weight_ptr": _pointer(weight),
        "ids_ptr": _pointer(ids), "result_ptr": _pointer(result),
        "source_feature_stride": _strides(source)[-1], "ids_stride": _strides(ids)[-1],
        "result_feature_stride": _strides(result)[-1], "weight_expert_stride": expert_stride,
        "weight_row_stride": row_stride, "aligned_weight": _weight_aligned(weight),
        "experts": parameters["experts"], "width": parameters["width"], "k": parameters["k"],
        "tile_n": parameters["tile_n"], "warps": parameters["compute_num_warps"],
    }


@register_builtin_family_encoder("routed_bank_gate_up")
def _bind_gate_up(raw):
    source, gate, up, ids = (formal["buffers"][0] for formal in raw["inputs"])
    result = raw["outputs"][0]["buffers"][0]
    up_expert_stride, up_row_stride, _ = _strides(up)
    return {
        **_bind_projection(raw, source, gate, ids, result),
        "gate_ptr": _pointer(gate), "up_ptr": _pointer(up),
        "up_expert_stride": up_expert_stride, "up_row_stride": up_row_stride, "aligned_up": _weight_aligned(up),
        "result_route_stride": _strides(result)[-2],
    }


@register_builtin_family_encoder("routed_bank_down")
def _bind_down(raw):
    source, weight, ids, scores = (formal["buffers"][0] for formal in raw["inputs"])
    result = raw["outputs"][0]["buffers"][0]
    return {
        **_bind_projection(raw, source, weight, ids, result),
        "source_route_stride": _strides(source)[-2], "scores_ptr": _pointer(scores),
        "scores_stride": _strides(scores)[-1], "q5": raw["parameters"]["encoding"] == "q5_k",
    }
