# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit owner-local broadcasting, preserving outer/vector units."""

from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _active_prefix_size,
    _tensor_type,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.fusion import (
    decode_fusion_attrs,
    emit_body,
    raw_semantics,
    triton_type,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset, emit_scalar_immediate
from flagmega.errors import CodegenError
from flagmega.ir import Node
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.broadcast_to import BroadcastTo
from flagmega.ir.types.distributed_inference import tensor_of


def contiguous_slice_offset(expr: str, tile: int) -> str:
    parts = expr.strip().split()
    if (
        len(parts) not in (9, 11)
        or parts[:2] != ["offsets", "//"]
        or parts[3] != "*"
        or parts[5:8] != ["+", "offsets", "%"]
        or (len(parts) == 11 and parts[9] != "+")
    ):
        return expr
    nums = (parts[2], parts[4], parts[8], parts[10] if len(parts) == 11 else "0")
    if not all(item.isdigit() for item in nums):
        return expr
    width, stride, mod_width, col = (int(item) for item in nums)
    if width != mod_width or width <= 0 or tile <= 0 or width % tile != 0:
        return expr
    delta = stride - width
    prefix = f"start // {width} * ({delta}) + " if delta else ""
    suffix = f" + {col}" if col else ""
    return f"{prefix}offsets{suffix}"


@register_builtin_family_encoder('broadcast_to')
def broadcast_to_call(raw):
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer, _scalar_local_domain
    from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    input_type, output_type = _tensor_type(source["abi"]), _tensor_type(result["abi"])
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    if BroadcastTo.infer_call_type((Node("source", "builtin.var", (), input_type), ), attrs) != output_type:
        raise CodegenError("BroadcastTo ABI does not match the operation's owner mapping.")
    input_tensor, output_tensor = tensor_of(input_type), tensor_of(output_type)
    domain = _scalar_local_domain(result["abi"], "_fm_offsets", bounded=True)
    offset = output_tensor.rank - input_tensor.rank
    coordinates = tuple("0" if dim.is_fixed and dim.fixed_value == 1 else domain["local_coordinates"][axis + offset]
                        for axis, dim in enumerate(input_tensor.shape))
    input_lanes = getattr(input_tensor.dtype, "lanes", ())
    output_lanes = getattr(output_tensor.dtype, "lanes", ())
    source_lane = None
    if input_lanes:
        lane_offset = len(output_lanes) - len(input_lanes)
        terms = [
            f"((({domain['lane_coordinate']}) // {prod(output_lanes[i + lane_offset + 1:])}) % {extent})"
            f" * {prod(input_lanes[i + 1:])}" for i, extent in enumerate(input_lanes) if extent != 1
        ]
        source_lane = " + ".join(terms) or "0"
    scalar = source["abi"]["storage"] == "scalar"
    source_value = None
    if scalar:
        source_value = (emit_scalar_immediate(source["abi"], source["runtime_argument"])
                        if source["runtime_value_kind"] == "immediate" else source["runtime_argument"])
    program = {}
    if has_ops(attrs):
        _, base, _ = raw_semantics(raw)
        pre, value = emit_body(attrs.get("pre_ops", {}).get("value"), "lhs_value", "pre_value")
        result_cast = f"base_result = ({value}).to({triton_type(base.type)})"
        post, value = emit_body(next(iter(attrs.get("post_ops", ())), None), "base_result", "post_result")
        program = {"fusion_lines": (*pre, result_cast, *post), "fusion_value": value}
    from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import fixed_tensor_partition

    fixed_tile = raw["parameters"].get("fixed_tensor_tile")
    tile = fixed_tile or raw["parameters"].get("task_mapping", {}).get(
        "tile_size", int(raw["parameters"]["elements_per_program"]),
    )
    return {
        **program,
        **({"tile_task": True} if "task_mapping" in raw["parameters"] else {}),
        **({"task_partition": fixed_tensor_partition(domain["capacity"], fixed_tile)} if fixed_tile else {}),
        **({"flat_tensor_tiles": True, "requires_task_launch": True}
           if raw["parameters"].get("corex_tensor_tiles") is True else {}),
        "writer_active":
        _canonical_writer_active(result["abi"]),
        "source":
        None if scalar else _pointer(source),
        "scalar_value":
        source_value,
        "source_offset":
        None if scalar else emit_local_scalar_offset(source["abi"], coordinates, lane_coordinate=source_lane,
                                                     bounded_vars=domain.get("bounded_vars")),
        "result":
        _pointer(result),
        "result_offset":
        emit_local_scalar_offset(result["abi"], domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
                                 bounded_vars=domain.get("bounded_vars")),
        "capacity":
        domain["capacity"],
        **({"active_elements": _active_prefix_size(result["abi"], None, scale=result["abi"]["scalar_lane_count"])}
           if result["abi"].get("active_shape_data") else {}),
        "active":
        domain["active"],
        "tile":
        tile,
    }
