# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Self-contained Triton candidate selection and call encoding for fused SwiGLU."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.families.selection.workspaces import register_workspace_calculator
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import (
    propose_tiled_region,
    register_fused_region_provider,
)
from flagmega.contracts.hardware_model import PolicyThresholds
from flagmega.ir import DType, Node
from flagmega.ir.types.distributed_inference import tensor_of


@register_fused_region_provider("swiglu", "scaled_swiglu")
def propose_swiglu_region(node: Node, context, hint: Mapping[str, object]):
    thresholds = getattr(getattr(context.target, "hardware", None), "policy_thresholds", None) or PolicyThresholds()
    return propose_tiled_region(node, context, str(hint["fusion_kind"]), thresholds.swiglu_max_tile)


@register_builtin_family_encoder("swiglu", "scaled_swiglu")
def swiglu_call(raw) -> dict[str, object]:
    src = raw["inputs"][0]["buffers"][0]
    dst = raw["outputs"][0]["buffers"][0]
    _, full_w = _static_shape(src["abi"], "local_capacity_shape")
    half = full_w // 2
    tile_n = int(raw.get("parameters", {}).get("tile_n", min(2048, _next_power_of_two(half))))
    attrs = raw.get("semantic_attrs", {})
    gate_first = bool(attrs.get("gate_first", True))
    scales = _pointer(raw["inputs"][1]["buffers"][0]) if len(raw["inputs"]) == 2 else None
    return {
        "source": _pointer(src),
        "result": _pointer(dst),
        "rows": emit_active_extent(src["abi"], 0),
        "half": half,
        "full_w": full_w,
        "tile_n": tile_n,
        "tiles_per_row": -(-half // tile_n),
        "gate_offset": 0 if gate_first else half,
        "up_offset": half if gate_first else 0,
        "out_dtype": _triton_dtype(dst["abi"]["scalar_dtype"]),
        "scales": scales,
    }


__all__ = ["propose_swiglu_region", "swiglu_call"]


@register_fused_region_provider("iq4_xs_swiglu")
def propose_iq4_xs_swiglu_region(node: Node, context, _hint: Mapping[str, object]):
    implementations = context.implementations("iq4_xs_swiglu", node=node)
    if not implementations:
        return None
    tile_n = int(implementations[0].parameters["tile_n"])
    return propose_tiled_region(node, context, "iq4_xs_swiglu", tile_n)


@register_builtin_family_encoder("iq4_xs_swiglu")
def iq4_xs_swiglu_call(raw) -> dict[str, object]:
    source, gate, up = (arg["buffers"][0] for arg in raw["inputs"])
    output = raw["outputs"][0]["buffers"][0]
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    return {
        "source": _pointer(source),
        "gate_weight": _pointer(gate),
        "up_weight": _pointer(up),
        "result": _pointer(output),
        "k": k,
        "tile": int(raw["parameters"]["tile_n"]),
        "warps": int(raw["parameters"]["compute_num_warps"]),
        "gate_alignment": 8 if gate["abi"].get("alignment_bytes", 1) % 8 == 0 else 1,
        "up_alignment": 8 if up["abi"].get("alignment_bytes", 1) % 8 == 0 else 1,
        "wide_source": source["abi"].get("alignment_bytes", 1) % 16 == 0,
    }


@register_workspace_calculator("q4_0_swiglu")
def _reserve_q4_0_swiglu_workspaces(*, module, node, workspace, **_):
    lhs = tensor_of(module.node_map[node.inputs[0]].type)
    workspace("prepared_value", DType.FLOAT32, (lhs.shape[-1].fixed_value,), 128)


@register_fused_region_provider("q4_0_swiglu")
def propose_q4_0_swiglu_region(node: Node, context, _hint: Mapping[str, object]):
    implementations = context.implementations("q4_0_swiglu", node=node)
    if not implementations:
        return None
    return propose_ragged(node, context, "q4_0_swiglu", 1, tile=1, implementations=implementations[:1])


@register_builtin_family_encoder("q4_0_swiglu")
def q4_0_swiglu_call(raw) -> dict[str, object]:
    from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.ascend.c220.vocab import (
        prep_fp8_schedule,
        split_k_group_tile,
    )

    source, gate, up = (arg["buffers"][0] for arg in raw["inputs"])
    output = raw["outputs"][0]["buffers"][0]
    prepared = _buffer(raw, "workspaces", "prepared_value")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    _, width = _static_shape(output["abi"], "local_capacity_shape")
    params = raw["parameters"]
    vector_cores = int(params.get("vector_cores", 48))
    warps = int(params.get("compute_num_warps", 1))
    planar_layout = params.get("planar_q4_0_layout")
    fp16_codes = bool(params.get("planar_q4_0_fp16_codes", False))
    split_k = int(params.get("planar_q4_0_split_k", 1))
    tile = int(params.get("planar_q4_0_tile_n") or params["tile_n"])
    groups = k // 32
    prep_grid, prep_group_tile = prep_fp8_schedule(k, vector_cores)
    prep_single_wave = prep_grid * prep_group_tile >= groups
    src_ptr, prep_ptr = _pointer(source), _pointer(prepared)
    gate_ptr, up_ptr, res_ptr = _pointer(gate), _pointer(up), _pointer(output)
    if planar_layout == "tiled_k_major" and fp16_codes and split_k > 1:
        partials = _buffer(raw, "workspaces", "swiglu_partials")
        part_ptr = _pointer(partials)
        tiles = width // tile
        group_tile = split_k_group_tile(groups, tile, split_k)
        partials_opts = {"num_stages": 2, "enable_ubuf_saving": True}
        return {
            "native_phases": (
                ("prepare", (prep_grid, 1, 1), warps, None),
                ("partials", (2 * tiles * split_k, 1, 1), warps, None, {"phase_launch_options": partials_opts}),
                ("finalize", (tiles, 1, 1), warps, None),
            ),
            "q4_0_swiglu_args": {
                "prepare": (src_ptr, prep_ptr, k, prep_group_tile, prep_single_wave),
                "partials": (prep_ptr, gate_ptr, up_ptr, part_ptr, k, width, tile, split_k, group_tile, 0),
                "finalize": (part_ptr, res_ptr, width, tile, split_k),
            },
        }
    max_tile_k = (512 // tile) * 32 if fp16_codes and tile <= 512 else 128
    tile_k = min(k, k & -k, max(32, max_tile_k))
    cores = min(vector_cores, -(-width // tile))
    return {
        "native_phases": (
            ("prepare", (prep_grid, 1, 1), warps, None),
            ("swiglu", (cores, 1, 1), warps, None),
        ),
        "q4_0_swiglu_args": {
            "prepare": (src_ptr, prep_ptr, k, prep_group_tile, prep_single_wave),
            "swiglu": (
                prep_ptr, gate_ptr, up_ptr, res_ptr, k, width, tile, tile_k,
                planar_layout == "tiled_k_major", fp16_codes,
            ),
        },
    }
