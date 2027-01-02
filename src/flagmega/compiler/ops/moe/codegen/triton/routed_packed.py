# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and bind SM90 singleton expert fusions over native packed rows."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import logical_type


def _encoding_matches(contract, encoding: str) -> bool:
    single = contract.get("weight_encoding")
    if single is not None and str(single).lower() != encoding:
        return False
    allowed = contract.get("weight_encodings")
    return allowed is None or encoding in {str(item).lower() for item in allowed}


@register_fused_region_provider("routed_bank_gate_up", "routed_bank_down")
def _propose_routed_packed(node, context, hint):
    family = hint["fusion_kind"]
    encoding = str(hint["encoding"]).lower()
    impls = tuple(
        impl for impl in context.implementations(family, node=node)
        if family in impl.contract.get("fusion_kinds", ())
        and _encoding_matches(impl.contract, encoding)
    )
    if not impls:
        return None
    weight = logical_type(context.module.node_map[node.inputs[1]].type)
    experts, rows, width = (dim.fixed_value for dim in weight.shape)
    impl = impls[0]
    work_items = (rows + int(impl.parameters["tile_n"]) - 1) // int(impl.parameters["tile_n"])
    if family == "routed_bank_gate_up":
        work_items *= 8
    semantic = {"experts": experts, "width": rows, "k": width, "encoding": hint["encoding"]}
    if impl.contract.get("vector_core_work_distribution"):
        cores = max(1, int(context.target.capability.vector_core_num))
        semantic["vector_cores"] = cores
        return propose_ragged(
            node, context, family, 1, tile=1, implementations=(impl,),
            semantic_parameters=semantic,
        )
    return propose_ragged(
        node, context, family, work_items, implementations=(impl,),
        semantic_parameters=semantic,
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
    planar_layout = parameters.get("planar_q4_0_layout")
    tile_n = int(parameters.get("planar_q4_0_tile_n") or parameters["tile_n"])
    return {
        "source_ptr": _pointer(source), "weight_ptr": _pointer(weight),
        "ids_ptr": _pointer(ids), "result_ptr": _pointer(result),
        "source_feature_stride": _strides(source)[-1], "ids_stride": _strides(ids)[-1],
        "result_feature_stride": _strides(result)[-1], "weight_expert_stride": expert_stride,
        "weight_row_stride": row_stride, "aligned_weight": _weight_aligned(weight),
        "experts": parameters["experts"], "width": parameters["width"], "k": parameters["k"],
        "tile_n": tile_n, "warps": parameters["compute_num_warps"],
        "planar": planar_layout == "matrix",
        "planar_kmajor": planar_layout == "tiled_k_major",
    }


@register_builtin_family_encoder("routed_bank_gate_up")
def _bind_gate_up(raw):
    source, gate, up, ids = (formal["buffers"][0] for formal in raw["inputs"])
    result = raw["outputs"][0]["buffers"][0]
    up_expert_stride, up_row_stride, _ = _strides(up)
    bound = {
        **_bind_projection(raw, source, gate, ids, result),
        "gate_ptr": _pointer(gate), "up_ptr": _pointer(up),
        "up_expert_stride": up_expert_stride, "up_row_stride": up_row_stride, "aligned_up": _weight_aligned(up),
        "result_route_stride": _strides(result)[-2],
    }
    params = raw["parameters"]
    split_k = int(params.get("planar_q4_0_split_k", 1))
    if raw.get("variant") == "c220_q4_0_planar":
        cores = int(params.get("vector_cores", 48))
        if (
            bound["planar_kmajor"] and split_k > 1
            and bound["result_route_stride"] == bound["width"]
            and bound["result_feature_stride"] == 1
        ):
            partials = _buffer(raw, "workspaces", "routed_partials")
            elements = 8 * bound["width"]
            reduce_tile = 256
            reduce_grid = -(-elements // reduce_tile)
            tasks = 2 * 8 * (bound["width"] // bound["tile_n"]) * split_k
            bound.update(
                native_phases=(
                    ("partials", (tasks, 1, 1), bound["warps"], None, {"phase_launch_options": {"num_stages": 2}}),
                    ("reduce", (reduce_grid, 1, 1), bound["warps"], None),
                ),
                routed_args={
                    "partials": (
                        bound["source_ptr"], bound["gate_ptr"], bound["up_ptr"], bound["ids_ptr"],
                        _pointer(partials), bound["experts"], bound["width"], bound["k"],
                        bound["tile_n"], split_k, bound["source_feature_stride"],
                        bound["weight_expert_stride"], bound["up_expert_stride"], bound["ids_stride"],
                    ),
                    "reduce": (_pointer(partials), bound["result_ptr"], elements, split_k, reduce_tile),
                },
            )
        else:
            tasks = 8 * -(-bound["width"] // bound["tile_n"])
            bound.update(
                native_phases=(("gemv", (min(cores, tasks), 1, 1), bound["warps"], None),),
                routed_args={
                    "gemv": (
                        bound["source_ptr"], bound["gate_ptr"], bound["up_ptr"], bound["ids_ptr"],
                        bound["result_ptr"], bound["experts"], bound["width"], bound["k"],
                        bound["tile_n"], bound["source_feature_stride"],
                        bound["weight_expert_stride"], bound["weight_row_stride"],
                        bound["up_expert_stride"], bound["up_row_stride"], bound["ids_stride"],
                        bound["result_route_stride"], bound["result_feature_stride"],
                        bound["planar"], bound["planar_kmajor"],
                    ),
                },
            )
    return bound


@register_builtin_family_encoder("routed_bank_down")
def _bind_down(raw):
    source, weight, ids, scores = (formal["buffers"][0] for formal in raw["inputs"])
    result = raw["outputs"][0]["buffers"][0]
    bound = {
        **_bind_projection(raw, source, weight, ids, result),
        "source_route_stride": _strides(source)[-2], "scores_ptr": _pointer(scores),
        "scores_stride": _strides(scores)[-1], "q5": raw["parameters"]["encoding"] == "q5_k",
    }
    params = raw["parameters"]
    route_groups = int(params.get("planar_q4_0_split_k", 1))
    if raw.get("variant") == "c220_q4_0_planar":
        cores = int(params.get("vector_cores", 48))
        if bound["planar_kmajor"] and route_groups == 8:
            partials = _buffer(raw, "workspaces", "routed_partials")
            tiles = bound["width"] // bound["tile_n"]
            bound.update(
                native_phases=(
                    ("partials", (8 * tiles, 1, 1), bound["warps"], None, {"phase_launch_options": {"num_stages": 2}}),
                    ("reduce", (tiles, 1, 1), bound["warps"], None),
                ),
                routed_args={
                    "partials": (
                        bound["source_ptr"], bound["weight_ptr"], bound["ids_ptr"], bound["scores_ptr"],
                        _pointer(partials), bound["experts"], bound["width"], bound["k"],
                        bound["tile_n"], cores, bound["source_route_stride"],
                        bound["source_feature_stride"], bound["weight_expert_stride"],
                        bound["ids_stride"], bound["scores_stride"],
                    ),
                    "reduce": (
                        _pointer(partials), bound["result_ptr"], bound["tile_n"], 8,
                        bound["result_feature_stride"],
                    ),
                },
            )
        else:
            tasks = -(-bound["width"] // bound["tile_n"])
            bound.update(
                native_phases=(("gemv", (min(cores, tasks), 1, 1), bound["warps"], None),),
                routed_args={
                    "gemv": (
                        bound["source_ptr"], bound["weight_ptr"], bound["ids_ptr"], bound["scores_ptr"],
                        bound["result_ptr"], bound["experts"], bound["width"], bound["k"],
                        bound["tile_n"], bound["source_route_stride"], bound["source_feature_stride"],
                        bound["weight_expert_stride"], bound["weight_row_stride"],
                        bound["ids_stride"], bound["scores_stride"], bound["result_feature_stride"],
                        bound["planar"], bound["planar_kmajor"],
                    ),
                },
            )
    return bound


@register_fused_region_provider("routed_bank_gate_up_q8", "routed_bank_down_q8")
def _propose_routed_q8(node, context, hint):
    family = hint["fusion_kind"]
    impls = context.implementations(family, node=node)
    if not impls:
        return None
    rows, width = hint["width"], hint["k"]
    bank = logical_type(context.module.node_map[node.inputs[1]].type)
    experts = bank.shape[0].fixed_value
    work = rows // impls[0].parameters["tile_n"]
    if family == "routed_bank_gate_up_q8":
        work *= 8
    return propose_ragged(
        node, context, family, work, implementations=impls[:1],
        semantic_parameters={"width": rows, "k": width, "encoding": hint["encoding"], "experts": experts,
                             "enable_fp_fusion": False},
    )


def _dense_q8(buffer, shape):
    stride = 1
    strides = []
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    actual_strides = _strides(buffer)
    if len(actual_strides) != len(shape) or any(
        size > 1 and actual != expected
        for size, actual, expected in zip(shape, actual_strides, reversed(strides), strict=True)
    ):
        from flagmega.errors import CodegenError

        raise CodegenError("A packed routed Q8 operand requires contiguous scalar storage.")
    return _pointer(buffer)


def _q8_common(raw, weight, shape, value_shape, result_shape, ids_index):
    source = raw["inputs"][0]["buffers"][0]
    ids = raw["inputs"][ids_index]["buffers"][0]
    result = raw["outputs"][0]["buffers"][0]
    params = raw["parameters"]
    return {
        "source_ptr": _dense_q8(source, value_shape), "ids_ptr": _dense_q8(ids, (1, 8)),
        "weight_ptr": _dense_q8(weight, shape), "result_ptr": _dense_q8(result, result_shape),
        "k": params["k"], "width": params["width"], "tile_n": params["tile_n"],
        "warps": params["compute_num_warps"], "weight_aligned": weight["abi"].get("alignment_bytes", 1) % 8 == 0,
        "vector_source": source["abi"].get("alignment_bytes", 1) % 16 == 0,
    }


@register_builtin_family_encoder("routed_bank_gate_up_q8")
def _bind_q8_gate_up(raw):
    gate, up = (operand["buffers"][0] for operand in raw["inputs"][1:3])
    k, n, experts = (raw["parameters"][key] for key in ("k", "width", "experts"))
    bank = (experts, n * (k // 256) * 136)
    return {
        **_q8_common(raw, gate, bank, (1, k), (8, n), 3),
        "up_ptr": _dense_q8(up, bank), "up_aligned": up["abi"].get("alignment_bytes", 1) % 8 == 0, "cache": ".cs",
    }


@register_builtin_family_encoder("routed_bank_down_q8")
def _bind_q8_down(raw):
    weight = raw["inputs"][1]["buffers"][0]
    scores = raw["inputs"][3]["buffers"][0]
    parameters = raw["parameters"]
    k, n, experts = (parameters[key] for key in ("k", "width", "experts"))
    q5 = parameters["encoding"] == "q5_k"
    bank = (experts, n * (k // 256) * (176 if q5 else 136))
    return {
        **_q8_common(raw, weight, bank, (8, k), (1, n), 2),
        "scores_ptr": _dense_q8(scores, (1, 8)), "q5": q5, "iq4_dp4a": not q5,
        "preload": True, "cache": 1,
    }
