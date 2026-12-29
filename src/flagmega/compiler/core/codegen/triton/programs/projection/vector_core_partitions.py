# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vector core partitions."""


from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.launch import target_kernel_programs as target_kernel_programs
from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    int8_gemv_task_geometry as int8_gemv_task_geometry,
)
from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    nvfp4_gemv_schedule as nvfp4_gemv_schedule,
)
from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    nvfp4_gemv_task_geometry as nvfp4_gemv_task_geometry,
)
from flagmega.compiler.core.codegen.triton.implementation import ascend_wide_proj_geometry
from flagmega.errors import CodegenError
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


def _ascend_task_owner_partition(request, descriptor, selected, logical, tasks, target_capability):
    from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
        greedy_sample_strided_workers,
    )

    if len(selected) != 1 or logical != [1, 1, 1] or request.get("program_kind") != "ordinary":
        raise CodegenError("Ascend row tasks require one isolated ordinary call.")
    call = selected[0]
    width, tile, strided_convolution, greedy, strided, total_tiles = _ascend_task_extents(
        call, descriptor, tasks, target_capability
    )

    expected_tasks = -(-width // tile)
    if strided:
        expected_tasks = min(total_tiles, (target_capability or {}).get("vector_core_num", 0))
    elif greedy:
        cores = call["parameters"]["ascend_greedy_cores"]
        vector_cores = (target_capability or {}).get("vector_core_num")
        if vector_cores is not None and cores != vector_cores:
            raise CodegenError("Ascend greedy tasks must match the target vector core capacity.")
        expected_tasks = greedy_sample_strided_workers(width, tile, cores)
    elif call["family"] == "rms_norm_rope" or call["family"] == "hyper_inject":
        expected_tasks = min(expected_tasks, (target_capability or {}).get("vector_core_num", 0))
    elif call.get("wide_schedule") == "proj":
        parameters = call["parameters"]
        cores = parameters["ascend_vector_cores"]
        expected_tile, expected_tasks = ascend_wide_proj_geometry(width, parameters, cores)
        if tile != expected_tile:
            raise CodegenError("Ascend projection task tile differs from its selected geometry.")
    covers_tiles = 1 < tasks <= expected_tasks if strided_convolution else tasks == expected_tasks
    if (
        not covers_tiles
        or request["num_warps"] != 4
        or call.get("facts", {}).get("internal_grid_barriers", 0)
        or any(
            int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
            for side in ("inputs", "outputs")
            for binding in call[side]
            for buffer in binding.get("buffers", ())
        )
    ):
        raise CodegenError("Ascend row tasks must cover disjoint owner-local tiles.")
    partition = {"tasks_per_owner": tasks, "owner_count": 1, "order": "owner-then-task"}
    parameters = call["parameters"]
    stages = parameters.get("ascend_num_stages")
    if parameters.get("wide_schedule") == "vocab" and call.get("wide_schedule") != "vocab":
        stages = None
    if stages is not None:
        if type(stages) is not int or not 1 <= stages <= 8:
            raise CodegenError("Ascend pipeline stages must be an integer in [1, 8].")
        partition["ascend_num_stages"] = stages
    if "ascend_npu_options" in parameters:
        from flagmega.compiler.core.codegen.triton.implementation import ascend_npu_options

        partition["ascend_npu_options"] = ascend_npu_options(parameters["ascend_npu_options"])
    persistent = parameters.get("persistent_ascend", False)
    if type(persistent) is not bool:
        raise CodegenError("Ascend persistence must be a bool.")
    if persistent and call.get("wide_schedule") == "vocab" and call.get("persistent_ascend") is True:
        partition["persistent_ascend"] = True
    return partition


def _ascend_task_extents(call, descriptor, tasks, target_capability):
    strided_convolution = False
    total_tiles = None
    greedy = call["family"] == "greedy_sample" and call["variant"] == "distributed_argmax"
    strided = call["family"] in ("elementwise", "concat", "broadcast_to", "slice")
    if strided:
        tile = call["tile"]
        if call["family"] == "concat":
            width = sum(entry["capacity"] for entry in call["entries"])
            total_tiles = call["total_tiles"]
        else:
            width = call["local_capacity"] if call["family"] == "elementwise" else call["capacity"]
            total_tiles = -(-width // tile)
        if (
            descriptor.get("target_architecture") != "c220"
            or width < 2 * tile
            or call.get("task_launch_recipe") is not None
            or tasks != min(total_tiles, (target_capability or {}).get("vector_core_num", 0))
        ):
            raise CodegenError("Ascend strided tasks must match the tile count and vector core capacity.")
    elif call.get("whole_head_cta"):
        width = call["task_partition"]["owner_extent"]
        tile = call["task_partition"]["task_extent"]
    elif call["family"] == "hyper_inject" and call["variant"] == "ascend_tiles":
        tile = call["tile"]
        width = call["local_width"] * call["tokens"]
        if (
            descriptor.get("target_architecture") != "c220"
            or call["width"] % tile
            or call["local_width"] != call["width"] * call["gates"]
        ):
            raise CodegenError("Ascend HyperInject requires aligned tiles over complete streams.")
    elif call["family"] == "gated_residual_inject" and call["variant"] == "q4_0_planar":
        tile = call["chunk"]
        width = tasks * tile
        if (
            tasks != call["tasks"]
            or tasks != (target_capability or {}).get("vector_core_num")
            or tile != -(-call["d"] // tasks)
        ):
            raise CodegenError("Ascend injection tasks must partition the projected columns.")
    elif call["family"] == "dense_matmul" and call["variant"] == "warp_gemv":
        width, tile = call["local_n_capacity"], call["tile_n"]
    elif greedy:
        if (
            not call.get("single_owner")
            or tasks != call.get("partial_workspace_slots")
            or "ascend_greedy_cores" not in call["parameters"]
        ):
            raise CodegenError("Ascend greedy tasks require one owner and one workspace slot per worker.")
        width, tile = call["local_capacity"], call["tile"]
    elif call["family"] == "embedding" and call.get("weight_encoding") in ("Q4_0", "Q8_0"):
        width, tile = call["rows"], 1
    elif call["family"] == "embedding" and call["byte_feature_tile"]:
        width, tile = call["local_capacity"], call["byte_feature_tile"]
    else:
        width, tile, strided_convolution = _ascend_projection_task_extents(call)
    return width, tile, strided_convolution, greedy, strided, total_tiles


def _ascend_projection_task_extents(call):
    strided_convolution = False
    if call["family"] == "gdn_recurrent" and call["variant"] in ("persistent", "contiguous"):
        width, tile = call["local_capacity"], call["value_dim"]
        if (
            width != call["value_heads"] * tile
            or call["variant"] == "persistent"
            and not call["uniform_projection_rows"]
        ):
            raise CodegenError("Ascend recurrent tasks require complete, disjoint value heads.")
    elif call["family"] == "gdn_convolution" and call["variant"] == "contiguous":
        width, tile = call["local_capacity"], call["tile"]
        strided_convolution = True
    elif call["variant"] == "simt" and call.get("weight_encoding") in ("Q4_0", "Q8_0"):
        if call["family"] in ("block_fp8", "gated_block_fp8", "interleaved_projection"):
            width, tile = call["local_n_capacity"], call["tile_n"]
        elif call["family"] in ("sparse_experts_gate_up", "sparse_experts_down"):
            width, tile = call["scalar_n"], call["block_n"]
        else:
            raise CodegenError("Unsupported Ascend quantized row partition.")
    else:
        raise CodegenError("Unsupported Ascend row partition.")
    return width, tile, strided_convolution


def _ascend_sibling_partition(module, request, descriptor, selected, events, function):
    from flagmega.abi.programs.composition import independent_vector_core_tasks
    from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import _task_owner_partition
    from flagmega.compiler.core.codegen.triton.programs.projection.structured_epilogues import _hc_buffers

    tasks = request["tasks_per_owner"]
    call_tasks = independent_vector_core_tasks(module, request["calls"], module.function_map[function])
    mesh = request.get("execution_mesh", {})
    if (
        descriptor.get("target_architecture") != "c220"
        or request.get("program_kind") != "ordinary"
        or request.get("requires_grid_wide_sync") is not False
        or mesh.get("kind") != "fixed"
        or mesh.get("mapping") != "row_major"
        or tuple(mesh.get("shape", ())) != (1,)
        or "launch_recipe" in request
        or tuple(request["grid"]) != (tasks, 1, 1)
        or call_tasks is None
        or max(call_tasks) != tasks
        or tuple(selected) != tuple(request["calls"])
        or len(events) != len(selected)
        or any(
            event["kind"] != "tir.kernel_call"
            or event.get("barrier_before")
            or event.get("participation_active", "True") != "True"
            for event in events
        )
        or any(
            int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
            for call in selected.values()
            for side in ("inputs", "outputs")
            for buffer in _hc_buffers(call, side)
        )
    ):
        raise CodegenError("Ascend sibling tasks require two independent, barrier-free AIV calls.")

    partition = None
    for event, count in zip(events, call_tasks, strict=True):
        if count > 1:
            part = _task_owner_partition(
                {**request, "tasks_per_owner": count, "grid": (count, 1, 1)},
                descriptor,
                [selected[event["call"]]],
                target_capability=module.metadata.get("target_capability"),
            )
            if count == tasks:
                partition = part
        if count < tasks:
            event["participation_active"] = f"_flagmega_task_index < {count}"
    return partition
