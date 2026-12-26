# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel launch geometry."""

from math import prod

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.launch import target_kernel_programs as target_kernel_programs
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    int8_gemv_task_geometry as int8_gemv_task_geometry,
)
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    nvfp4_gemv_schedule as nvfp4_gemv_schedule,
)
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    nvfp4_gemv_task_geometry as nvfp4_gemv_task_geometry,
)
from flagmega.codegen.triton.programs.owner_task_partition import (
    verify_owner_local_task_writes as _verify_owner_local_task_writes,
)
from flagmega.codegen.triton.programs.owner_task_partition import (
    verify_whole_head_partition as _verify_whole_head_partition,
)
from flagmega.errors import CodegenError
from flagmega.ir.formats.block_formats import (
    Q5_V4_SPLIT_GEOMETRIES,
)
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


# (selection suffix, output rows per CTA, warps per CTA)
def _q8_program_options(calls, launch):
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.dispatch import q8_program_options

    return q8_program_options(calls, launch)


IQ4_V2_ROW_GEOMETRIES = (
    ("", 4, 4),
    ("_t8w8", 8, 8),
    ("_t8w4", 8, 4),
    ("_t16w8", 16, 8),
    ("_t16w16", 16, 16),
    ("_t32w16", 32, 16),
    ("_t32w32", 32, 32),
)
IQ4_V2_SPLIT_K_GEOMETRIES = (
    ("_t16w32", 16, 32),
    ("_t8w16", 8, 16),
    ("_t8w32", 8, 32),
    ("_t4w16", 4, 16),
)


def _events(events):
    for event in events:
        yield event
        if event["kind"] == "loop":
            yield from _events(event["events"])


def _incoming_completion(events):
    events = [dict(v) for v in events]
    while events and events[0]["kind"] == "barrier" and events[0]["scope"] in {"grid", "block"}:
        events.pop(0)
    if events and events[0]["kind"] != "barrier" and events[0].get("barrier_scope") in {"grid", "block"}:
        events[0]["barrier_before"] = False
    return events


def _entry_item_id(event, function):
    # Match the structured identity used by describe_function_schedule.
    # A loop is one indivisible region; its body is never unrolled for cuts.
    return f"{function}.{event['loop_var']}" if event["kind"] == "loop" else str(event["call"])


def _amd_native_gemv_geometry(encoding, rows, width, amd_tile):
    if (
        encoding in ("Q4_K", "Q4_0X8", "Q6_K")
        and rows == 1
        and amd_tile >= 4
        and amd_tile % 4 == 0
        and width > amd_tile
        and width % amd_tile == 0
    ):
        return width // amd_tile, 4
    return None


def native_gemv_task_geometry(
    encoding,
    rows,
    width,
    serial_tile,
    *,
    q8_k=None,
    q5_tile=None,
    q5_warps=None,
    prepared_warps=None,
    iq4_tile=None,
    iq4_warps=None,
    iq4_gated=False,
    iq4_scheduled=False,
    amd_tile=None,
):
    """Return the CTA count and warps for a complete native GEMV partition."""
    if amd_tile is not None:
        return _amd_native_gemv_geometry(encoding, rows, width, amd_tile)
    if prepared_warps is not None:
        if (
            encoding == "Q6_K"
            and rows == 1
            and serial_tile in (4, 8)
            and width > serial_tile
            and width % serial_tile == 0
            and prepared_warps in (2, 4, 8)
            and serial_tile % prepared_warps == 0
        ):
            return width // serial_tile, prepared_warps
        return None
    if encoding not in ("Q8_0", "Q6_K", "Q5_K", "IQ4_XS") or rows != 1 or serial_tile != 16:
        return None
    # The K256 fold uses four output rows per warp. Two warps admit more
    # resident CTAs at the head's register footprint.
    tile, warps = (8, 2) if encoding == "Q6_K" else (16, 4)
    if encoding == "IQ4_XS" and iq4_scheduled:
        from flagmega.codegen.triton.catalogs.quantized.block_fp8 import IQ4_DP4A_GEOMETRIES

        tile, warps = iq4_tile, 4 if iq4_warps is None else iq4_warps
        if (tile, warps) not in IQ4_DP4A_GEOMETRIES:
            return None
    elif encoding == "IQ4_XS":
        if iq4_warps is None and iq4_tile not in (1, 2, 4):
            return None
        if iq4_warps is not None:
            if not iq4_v2_geometry_supported(iq4_tile, iq4_warps, gated=iq4_gated):
                return None
            warps = iq4_warps
        tile = iq4_tile
    if encoding == "Q5_K":
        if q5_warps is None and q5_tile not in (4, 8):
            return None
        if q5_warps is not None:
            if (q5_tile, q5_warps) not in (
                (16, 8),
                (32, 8),
                (16, 4),
                (8, 4),
                (24, 8),
                (32, 16),
                (16, 16),
                (4, 4),
                *Q5_V4_SPLIT_GEOMETRIES,
            ):
                return None
            warps = q5_warps
        tile = q5_tile
    if q8_k is not None:
        tile = q8_k256_tile(width, q8_k) if encoding == "Q8_0" else None
        if tile is None:
            return None
        warps = tile // 4
    if width > tile and width % tile == 0:
        return width // tile, warps
    return None


def iq4_v2_geometry_supported(tile, warps, *, gated):
    geometries = IQ4_V2_ROW_GEOMETRIES + (IQ4_V2_SPLIT_K_GEOMETRIES if gated else ())
    return any((tile, warps) == (rows_per_cta, warps_per_cta) for _, rows_per_cta, warps_per_cta in geometries)


def greedy_sample_chunk(vocab_size, vocab_tile, owner_ctas):
    total_tiles = -(-vocab_size // vocab_tile)
    return -(-total_tiles // owner_ctas) * vocab_tile


def greedy_sample_strided_workers(vocab_size, vocab_tile, core_count):
    return min(core_count, -(-vocab_size // vocab_tile))


def greedy_sample_phase_geometry(vocab_size, vocab_tile, workspace_slots, sm_count):
    if vocab_size <= 0 or vocab_tile <= 0 or workspace_slots <= 1:
        return None
    if -(-vocab_size // vocab_tile) <= 4:
        return None
    max_owners = min(workspace_slots, sm_count) if sm_count and sm_count > 0 else workspace_slots
    if max_owners <= 1:
        return None
    chunk = greedy_sample_chunk(vocab_size, vocab_tile, max_owners)
    owner_ctas = -(-vocab_size // chunk)
    return (owner_ctas, chunk, 4, 1) if owner_ctas > 1 else None


def _verify_native_routed_partition(request, selected, native, tasks, grid):
    # Routed projections own one complete buffer. Only the standalone combine
    # has a recipe that scales its native capacity grid with the active rows.
    if (
        len(selected) != 1
        or grid != native["routed_grid"]
        or tasks != 1
        or request["num_warps"] != 4
        or request.get("program_kind", "ordinary") != "ordinary"
        or ("launch_recipe" in request and native["family"] != "routed_experts_combine")
    ):
        raise CodegenError("Routed experts require an independent four-warp launch on the native grid.")


def _task_owner_partition(request, descriptor, selected, *, events=(), target_capability=None):
    """Validate interleaved CTA tasks against each callee's write partition."""
    from flagmega.codegen.triton.programs.projection.vector_core_partitions import _ascend_task_owner_partition

    tasks = request.get("tasks_per_owner", 1)
    if type(tasks) is not int or tasks < 1:
        raise CodegenError("Kernel program tasks_per_owner must be a positive integer.")
    grid = list(request.get("grid", descriptor["grid"]))
    logical = descriptor["grid"]
    vectorized = [call for call in selected if call.get("q8_schedule") == "vectorized"]
    if vectorized and (len(selected) != 1 or tasks == 1 or "grid" not in request or "launch_recipe" in request):
        raise CodegenError("Vectorized Q8_0 requires one explicit ordinary task-owner launch.")
    _verify_whole_head_partition(request, selected, tasks, grid)

    native = [call for call in selected if "routed_grid" in call]
    if native:
        _verify_native_routed_partition(request, selected, native[0], tasks, grid)
        if "launch_recipe" not in request:
            return None
    if "launch_recipe" in request or any(call.get("requires_task_launch") for call in selected):
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        recipe = TaskLaunchRecipe.from_data(request.get("launch_recipe"))
        if (
            tasks != 1
            or tuple(grid) != recipe.grid_upper_bound
            or len(selected) != 1
            or plain_package_value(selected[0].get("task_launch_recipe")) != recipe.to_data()
        ):
            raise CodegenError("Dynamic program task/tail coverage differs from its selected callee ABI.")
        if any(
            int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
            for call in selected
            for side in ("inputs", "outputs")
            for binding in call.get(side, ())
            for buffer in binding.get("buffers", ())
        ):
            raise CodegenError("Independent task entries require CHIP storage across their callee ABI.")
        return None
    if "execution_mesh" in request:
        from flagmega.ir.types.distributed_type import placement_from_data

        domain = placement_from_data(request["data_placement"])
        logical = [domain.physical_level_size("b"), 1, 1]
    if (
        tasks == 1
        and "execution_mesh" in request
        and (grid != logical or request["execution_mesh"].get("mapping") == "x-fast")
    ):
        mesh_shape = tuple(request["execution_mesh"].get("shape", ()))
        expected = list((*mesh_shape, *(1 for _ in range(3 - len(mesh_shape)))))
        if (
            not 1 <= len(mesh_shape) <= 3
            or grid != expected
            or prod(grid) != logical[0]
            or not selected
            or not all(
                tuple(c.get("parameters", {}).get("program_grid", ())) == tuple(grid)
                and c.get("parameters", {}).get("program_owner_mapping") == "x-fast"
                and c.get("task_partition", {}).get("tasks_per_owner", 1) == 1
                and not c.get("internal_grid_barriers", 0)
                and not c.get("facts", {}).get("internal_grid_barriers", 0)
                and "grid_sync" not in c.get("facts", {}).get("requires", ())
                for c in selected
            )
            or any(
                int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
                for call in selected
                for side in ("inputs", "outputs")
                for binding in call.get(side, ())
                for buffer in binding.get("buffers", ())
            )
        ):
            raise CodegenError(
                "Kernel program physical grid requires an explicit task-to-owner ABI: mesh/mapping/barrier/pool "
                "mismatch."
            )
        if request["execution_mesh"].get("mapping") == "x-fast" or len(mesh_shape) == 3:
            raise CodegenError("Custom x-fast program requires the complete per-scalar writer proof.")
        return None
    if (
        len(grid) != 3
        or any(type(v) is not int or v <= 0 for v in grid)
        or tasks == 1
        and grid != logical
        or tasks > 1
        and (logical[1:] != [1, 1] or grid != [logical[0] * tasks, 1, 1])
    ):
        raise CodegenError("Kernel program physical grid requires an explicit task-to-owner ABI.")
    if tasks == 1:
        if any(c.get("task_partition", {}).get("tasks_per_owner", 1) != 1 for c in selected):
            raise CodegenError("Kernel program task count differs from its callee write partition.")
        return None
    if descriptor.get("platform") == "ascend":
        return _ascend_task_owner_partition(request, descriptor, selected, logical, tasks, target_capability)

    if not descriptor["distributed_entry"] or descriptor["grid_barrier_axis_groups"]:
        raise CodegenError("Task-to-owner programs require a flat full grid and owner-addressable pools.")
    from flagmega.codegen.triton.renderers.attention.paged_attention_mesh import (
        ATTENTION_MESH,
        verify_attention_head_mesh,
    )

    if plain_package_value(request.get("execution_mesh")) == ATTENTION_MESH.to_data():
        return verify_attention_head_mesh(request, descriptor, selected, events)
    _verify_owner_local_task_writes(
        request,
        logical,
        selected,
        tasks,
        vectorized,
        greedy_sample_chunk=greedy_sample_chunk,
        native_gemv_task_geometry=native_gemv_task_geometry,
    )

    return {"tasks_per_owner": tasks, "owner_count": logical[0], "order": "owner-then-task"}
