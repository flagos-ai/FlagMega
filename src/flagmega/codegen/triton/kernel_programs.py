# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit execution programs over a verified physical TIR schedule.

The target owns the requested cut and warp geometry. This projection preserves
all calls and their order, retains device rendezvous, and replaces only an
incoming chip/CTA boundary with the preceding kernel's stream completion.
Explicit concurrency requires the corresponding lifetime/dependency proof.
"""

import hashlib
import keyword
from math import prod
from collections.abc import Mapping

from flagmega.codegen.triton.package_plan import plain_package_value
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError

KERNEL_PROGRAM_SCHEMA = "flagmega.kernel-programs/v1"
KERNEL_PROGRAM_DAG_SCHEMA = "flagmega.kernel-programs/v2-dag"
KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA = "flagmega.kernel-programs/v3-dag-completion"
KERNEL_PROGRAM_MESH_SCHEMA = "flagmega.kernel-programs/v5-mesh"
KERNEL_PROGRAM_MESH_DAG_SCHEMA = "flagmega.kernel-programs/v7-mesh-dag"


def _valid_symbol(symbol):
    return (
        isinstance(symbol, str)
        and symbol.isidentifier()
        and not keyword.iskeyword(symbol)
        and not symbol.startswith("_flagmega_build_")
        and symbol not in {"FLAGMEGA_KERNEL_PROGRAMS", "FLAGMEGA_FUNCTION_OFFSET_TABLES", "FLAGMEGA_PROGRAM_EXECUTION"}
    )


def target_kernel_programs(module, capability):
    """Normalize explicit target requests while enforcing machine limits."""
    raw = module.metadata.get("kernel_program_partition")
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list)) or not raw:
        raise IRVerificationError("Kernel program partition must be a non-empty sequence.", stage=module.stage)
    from flagmega.ir.program_execution import verify_program_execution
    execution = verify_program_execution(module)
    programs = []
    symbols = set()
    for request in raw:
        if not isinstance(request, Mapping) or set(request) - {"symbol", "calls", "num_warps", "grid", "depends_on", "tasks_per_owner", "execution_mesh", "program_kind", "data_placement", "launch_recipe", "maxnreg", "function", "enable_static_shared", "requires_grid_wide_sync"}:
            raise IRVerificationError("Kernel program request has unknown fields.", stage=module.stage)
        symbol = request.get("symbol")
        calls = request.get("calls")
        warps = request.get("num_warps")
        if not _valid_symbol(symbol) or symbol in symbols:
            raise IRVerificationError("Kernel program symbols must be unique Python identifiers.", stage=module.stage)
        if not isinstance(calls, (tuple, list)) or not calls or any(not isinstance(c, str) or not c for c in calls):
            raise IRVerificationError(
                "Kernel program calls must be a non-empty sequence of call ids.", stage=module.stage
            )
        if (
            type(warps) is not int
            or warps not in (1, 2, 4, 8, 16, 32)
            or warps * capability.warp_size > capability.max_threads_per_block
        ):
            raise IRVerificationError(
                "Kernel program num_warps exceeds the target resource contract.", stage=module.stage
            )
        # num_warps is owned by TIR/Kernel and constrained by Distribution: see
        # ir/tir/execution_function.py. It is validated per program because the
        # register budget is a property of the program, not of the operators,
        # so it must be re-derived after a partition change rather than
        # inherited from a whole-model figure.
        grid = request.get("grid")
        tasks = request.get("tasks_per_owner", 1)
        if type(tasks) is not int or tasks < 1:
            raise IRVerificationError("Kernel program tasks_per_owner must be a positive integer.", stage=module.stage)
        if grid is not None and (
            not isinstance(grid, (tuple, list))
            or len(grid) != 3
            or any(type(value) is not int or value <= 0 for value in grid)
        ):
            raise IRVerificationError("Kernel program grid must contain three positive integers.", stage=module.stage)
        symbols.add(symbol)
        maxnreg = request.get('maxnreg')
        if maxnreg is not None:
            if (type(maxnreg) is not int or maxnreg < 8 or maxnreg > 256 or maxnreg % 8
                    or 'maxnreg' not in getattr(capability, 'supported_program_compile_options', ())):
                raise IRVerificationError('Program register cap is unsupported by this target/resource contract.', stage=module.stage)
        if 'enable_static_shared' in request:
            from flagmega.rules.ntt.r004_gdn_phase_bindings import supports_static_shared
            if type(request['enable_static_shared']) is not bool or not supports_static_shared(capability):
                raise IRVerificationError('Program enable_static_shared must be a supported strict bool.', stage=module.stage)
        if 'requires_grid_wide_sync' in request and type(request['requires_grid_wide_sync']) is not bool:
            raise IRVerificationError('Program requires_grid_wide_sync must be a strict bool.', stage=module.stage)
        mesh_fields = {"execution_mesh", "program_kind", "data_placement"}
        present = mesh_fields.intersection(request)
        if present and present != mesh_fields:
            raise IRVerificationError('Execution program mesh/kind/data mapping must be supplied together.', stage=module.stage)
        if present:
            from flagmega.codegen.triton.execution_programs import verify_program_mesh
            from flagmega.ir.execution_mesh import KernelProgramKind
            verify_program_mesh(module, request)
            try:
                KernelProgramKind(request['program_kind'])
            except (ValueError, TypeError) as exc:
                raise IRVerificationError('Unknown kernel program kind.', stage=module.stage) from exc
        programs.append(
            {
                "symbol": symbol,
                "calls": tuple(calls),
                "num_warps": warps,
                **({'function': request['function']} if execution is not None else {}),
                **({key: request[key] for key in mesh_fields} if present else {}),
                **({'launch_recipe': request['launch_recipe']} if 'launch_recipe' in request else {}),
                **({'maxnreg': maxnreg} if maxnreg is not None else {}),
                **({key: request[key] for key in ('enable_static_shared', 'requires_grid_wide_sync') if key in request}),
                **({"grid": tuple(request["grid"])} if "grid" in request else {}),
                **({"tasks_per_owner": tasks} if "tasks_per_owner" in request else {}),
                **({"depends_on": tuple(request["depends_on"])} if "depends_on" in request
                   and isinstance(request["depends_on"], (tuple, list)) else {}),
            }
        )
    from flagmega.ir.program_order import program_ancestors
    program_ancestors(raw)
    return tuple(programs)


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


def q8_k256_tile(n, k):
    """Resolve the output tile for an admitted native Q8_0 shape."""
    if k is None or k <= 0 or k % 256:
        return None
    if (n, k) == (512, 2048):
        return 8
    if (n, k) in {(2048, 512), (2048, 4096), (4096, 2048), (8192, 2048)}:
        return 16
    return None


def native_gemv_task_geometry(encoding, rows, width, serial_tile, *, q8_k=None, q5_tile=None, q5_warps=None):
    """Return the CTA count and warps for a complete native GEMV partition."""
    if encoding not in ("Q8_0", "Q6_K", "Q5_K") or rows != 1 or serial_tile != 16:
        return None
    # The K256 fold uses four output rows per warp. Two warps admit more
    # resident CTAs at the head's register footprint.
    tile, warps = (8, 2) if encoding == "Q6_K" else (16, 4)
    if encoding == "Q5_K":
        if q5_warps is None and q5_tile not in (4, 8):
            return None
        if q5_warps is not None:
            if (q5_tile, q5_warps) not in ((16, 8), (32, 8), (16, 4), (8, 4)):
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


def _task_owner_partition(request, descriptor, selected, *, events=()):
    """Validate interleaved CTA tasks against each callee's write partition."""
    tasks = request.get("tasks_per_owner", 1)
    if type(tasks) is not int or tasks < 1:
        raise CodegenError("Kernel program tasks_per_owner must be a positive integer.")
    grid = list(request.get("grid", descriptor["grid"]))
    logical = descriptor["grid"]
    vectorized = [call for call in selected if call.get("q8_schedule") == "vectorized"]
    if vectorized and (len(selected) != 1 or tasks == 1 or "grid" not in request or "launch_recipe" in request):
        raise CodegenError("Vectorized Q8_0 requires one explicit ordinary task-owner launch.")
    head_ctas = [call for call in selected if call.get("whole_head_cta")]
    if head_ctas:
        from .candidates.gdn_head_cta import VALUE_HEADS

        mesh = request.get("execution_mesh", {})
        placement = request.get("data_placement", {})
        if (len(selected) != 1 or tasks != VALUE_HEADS or grid != [VALUE_HEADS, 1, 1]
                or request["num_warps"] != head_ctas[0]["parameters"]["num_warps"]
                or request.get("program_kind") != "ordinary" or request.get("requires_grid_wide_sync") is not False
                or mesh.get("kind") != "fixed" or mesh.get("mapping") != "row_major"
                or tuple(mesh.get("shape", ())) != (1,) or tuple(placement.get("hierarchy", ())) != (1,)
                or placement.get("hierarchy_levels") != "b" or "launch_recipe" in request):
            raise CodegenError("Whole-head GDN requires an independent ordinary four-warp launch for one owner.")
    native = [call for call in selected if "routed_grid" in call]
    if native:
        # The native call owns its output tiles within one complete buffer
        # owner. Its physical grid is independent of the distribution mesh.
        if (len(selected) != 1 or grid != native[0]["routed_grid"] or tasks != 1
                or request["num_warps"] != 4 or request.get("program_kind", "ordinary") != "ordinary"
                or "launch_recipe" in request):
            raise CodegenError("Routed experts require an independent four-warp launch on the native grid.")
        return None
    if 'launch_recipe' in request:
        from flagmega.ir.launch_recipe import TaskLaunchRecipe
        recipe = TaskLaunchRecipe.from_data(request['launch_recipe'])
        if (tasks != 1 or tuple(grid) != recipe.grid_upper_bound or len(selected) != 1
                or plain_package_value(selected[0].get('task_launch_recipe')) != recipe.to_data()):
            raise CodegenError('Dynamic program task/tail coverage differs from its selected callee ABI.')
        if any(int(buffer.get('abi', {}).get('pool_scope_stride_bytes', 0))
               for call in selected for side in ('inputs', 'outputs')
               for binding in call.get(side, ()) for buffer in binding.get('buffers', ())):
            raise CodegenError('Independent task entries require CHIP storage across their callee ABI.')
        return None
    if 'execution_mesh' in request:
        from flagmega.ir.distributed_type import placement_from_data
        domain = placement_from_data(request['data_placement'])
        logical = [domain.physical_level_size('b'), 1, 1]
    if tasks == 1 and 'execution_mesh' in request and (
            grid != logical or request['execution_mesh'].get('mapping') == 'x-fast'):
        mesh_shape = tuple(request['execution_mesh'].get('shape', ()))
        expected = list((*mesh_shape, *(1 for _ in range(3 - len(mesh_shape)))))
        if (not 1 <= len(mesh_shape) <= 3 or grid != expected or prod(grid) != logical[0]
                or not selected or not all(
                    tuple(c.get('parameters', {}).get('program_grid', ())) == tuple(grid)
                    and c.get('parameters', {}).get('program_owner_mapping') == 'x-fast'
                    and c.get('task_partition', {}).get('tasks_per_owner', 1) == 1
                    and not c.get('internal_grid_barriers', 0)
                    and not c.get('facts', {}).get('internal_grid_barriers', 0)
                    and 'grid_sync' not in c.get('facts', {}).get('requires', ()) for c in selected)
                or any(int(buffer.get('abi', {}).get('pool_scope_stride_bytes', 0))
                       for call in selected for side in ('inputs', 'outputs')
                       for binding in call.get(side, ()) for buffer in binding.get('buffers', ()))):
            raise CodegenError('Kernel program physical grid requires an explicit task-to-owner ABI: mesh/mapping/barrier/pool mismatch.')
        # Existing row-major rank-two native implementations retain their
        # physical-access verifier. Explicit x-fast phase meshes additionally
        # bind the complete scalar census to the selected contract.
        if request['execution_mesh'].get('mapping') == 'x-fast' or len(mesh_shape) == 3:
            from flagmega.rules.ntt.r004_gdn_phase_bindings import verify_scalar_writer_proof
            for call in selected:
                verify_scalar_writer_proof(call, grid)
        return None
    if (len(grid) != 3 or any(type(v) is not int or v <= 0 for v in grid)
            or tasks == 1 and grid != logical
            or tasks > 1 and (logical[1:] != [1, 1] or grid != [logical[0] * tasks, 1, 1])):
        raise CodegenError("Kernel program physical grid requires an explicit task-to-owner ABI.")
    if tasks == 1:
        if any(c.get("task_partition", {}).get("tasks_per_owner", 1) != 1 for c in selected):
            raise CodegenError("Kernel program task count differs from its callee write partition.")
        return None
    if not descriptor["distributed_entry"] or descriptor["grid_barrier_axis_groups"]:
        raise CodegenError("Task-to-owner programs require a flat full grid and owner-addressable pools.")
    from .paged_attention_mesh import ATTENTION_MESH, verify_attention_head_mesh
    if plain_package_value(request.get("execution_mesh")) == ATTENTION_MESH.to_data():
        return verify_attention_head_mesh(request, descriptor, selected, events)
    routers = [call for call in selected if call["family"] == "fp32_router_logits"]
    if routers and (len(selected) != 1 or logical != [1, 1, 1]
                    or request.get("program_kind") != "ordinary"
                    or request["num_warps"] != routers[0]["parameters"]["num_warps"]
                    or request.get("requires_grid_wide_sync") is not False):
        raise CodegenError("FP32 router logits require an independent four-warp launch for one owner.")
    if len(selected) == 1 and selected[0]["family"] == "block_fp8":
        call = selected[0]
        width = call["local_n_capacity"]
        geometry = native_gemv_task_geometry(call["weight_encoding"], call["local_m"], width, call["tile_n"],
                                             q8_k=call["k"] if vectorized else None,
                                             q5_tile=call.get("dp4a_tile_n"),
                                             q5_warps=call.get("dp4a_warps"))
        mesh = request.get('execution_mesh', {})
        if (call["variant"] != "simt" or logical != [1, 1, 1]
                or geometry != (tasks, request["num_warps"])
                or request.get('program_kind', 'ordinary') != 'ordinary'
                or mesh.get('kind', 'fixed') != 'fixed'
                or mesh.get('mapping') not in (None, 'row_major')):
            raise CodegenError("Native GEMV tasks must partition one owner into complete N tiles.")
        call = {**call, "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True,
                                          "owner_extent": width, "task_extent": width // tasks}}
        selected = [call]
    if not selected or any(
        c.get("task_partition", {}).get("tasks_per_owner") != tasks
        or c["task_partition"].get("disjoint_writes") is not True
        or c["task_partition"].get("owner_extent") != tasks * c["task_partition"].get("task_extent", 0)
        or c.get("internal_grid_barriers", 0)
        for c in selected
    ):
        raise CodegenError("Every task-to-owner callee must prove complete disjoint output writes.")
    if any(
        int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
        for call in selected for side in ("inputs", "outputs")
        for binding in call[side] for buffer in binding.get("buffers", ())
    ):
        raise CodegenError("Task-to-owner callees cannot address writable CTA-private pool slices.")
    return {"tasks_per_owner": tasks, "owner_count": logical[0], "order": "owner-then-task"}


def _verify_q8_k256_views(call, descriptor, plan):
    """Check the typed named views before the emitter asserts load alignment."""
    n, k = call["local_n_capacity"], call["k"]
    row_bytes = 34 * (k // 32)
    pools = {pool["name"]: pool["nbytes"] for pool in descriptor["runtime_binding"]["pools"]}

    def view(side, formal, shape, strides, dtypes):
        binding, = next(group["buffers"] for group in call[side] if group["formal"] == formal)
        abi = binding["abi"]
        buffer = plan.buffer_map[abi["buffer"]]
        allocation = plan.physical_buffer_map[abi["physical_buffer"]]
        offset = abi["pool_byte_offset"]
        nbytes = prod(shape) * abi["scalar_itemsize"] * abi["scalar_lane_count"]
        if (abi["scalar_dtype"] not in dtypes or tuple(abi["logical_shape"]) != shape
                or tuple(abi["local_capacity_shape"]) != shape
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["active_shape_expressions"]) != tuple(map(str, shape))
                or abi.get("owner_count") != 1 or abi.get("placement_owner_count") != 1
                or abi.get("component_stride_scalar_elements") or abi.get("pool_scope_stride_bytes")
                or abi.get("coordinate_space") not in ("local", "canonical_global")
                or ("view_byte_offset" in abi)
                or (abi["coordinate_space"] == "canonical_global"
                    and tuple(abi["logical_coordinate_expressions"]) != ("local_coord_0", "local_coord_1"))
                or not abi.get("pooled") or abi["alignment_bytes"] < 16 or offset % 16
                or buffer.offset != offset or buffer.mem_span.nbytes < nbytes
                or not allocation.offset <= offset <= allocation.offset + allocation.nbytes - nbytes
                or offset + nbytes > pools.get(binding["runtime_argument"], 0)):
            raise CodegenError(f"Vectorized Q8_0 cannot prove the named {formal} view for {call['call']}.")
        return abi

    if (descriptor["target_architecture"] != "sm120" or call["variant"] != "simt"
            or call["weight_encoding"] != "Q8_0" or call["local_m"] != 1
            or q8_k256_tile(n, k) is None or row_bytes % 16):
        raise CodegenError(f"Invalid vectorized Q8_0 dispatch for {call['call']}.")
    weight = view("inputs", "weight", (n, row_bytes), (row_bytes, 1), ("uint8",))
    if weight["storage"] != "rdata" or weight["scalar_lane_count"] != 1:
        raise CodegenError(f"Vectorized Q8_0 requires a readonly packed byte view for {call['call']}.")
    floats = ("bfloat16", "float32")
    value = view("inputs", "value", (1, k), (k, 1), floats)
    if value["scalar_lane_count"] != 1:
        raise CodegenError(f"Vectorized Q8_0 requires scalar activations for {call['call']}.")
    result, = next(group["buffers"] for group in call["outputs"] if group["formal"] == "result")
    lanes = result["abi"]["scalar_lane_count"]
    view("outputs", "result", (1, n // lanes), (n, lanes), floats)


def describe_kernel_programs(module, plan, descriptor):
    """Bind complete entries or project cuts without changing buffer ownership."""
    raw = plan.get("programs")
    if module.metadata.get('kernel_program_execution') is not None:
        from .structured_programs import describe_structured_programs
        return describe_structured_programs(module, plan, descriptor)
    requested = module.metadata.get("kernel_program_partition")
    if raw is None:
        if requested is not None:
            raise CodegenError("Kernel program request has no matching target package plan.")
        if any(c.get("task_partition", {}).get("tasks_per_owner", 1) > 1 for c in descriptor["render_calls"]):
            raise CodegenError("Task-partitioned callees require an explicit execution program.")
        if any("routed_grid" in c for c in descriptor["render_calls"]):
            raise CodegenError("Routed experts require explicit native program cuts.")
        return {}
    if plain_package_value(raw) != plain_package_value(requested):
        raise CodegenError("Kernel program plan differs from its target-owned partition request.")
    return _describe_program_partition(module, raw, descriptor)


def _q8_program_options(selected, launch):
    """Propagate validated family options into the normal runtime spec."""
    from flagmega.ir.ops.math._iq4_q8 import OPS
    calls=[c for c in selected if c.get("family") in OPS.values()]
    if not calls: return
    if len(selected)!=1 or len(calls)!=1 or launch.get("program_kind") != ("persistent" if calls[0].get("variant") in ("r050_projection_consumer_prefetch_v1","r049_glu_consumer_prefetch_v1","r048_glu_larger_tiles_v1","r047_glu_occupancy_v1","r046_glu_staging_v1","r041_glu_transport_t3_compact","r041_glu_transport_t3","r038_glu_global_prefetch_v1","r006_glu_persistent_v1","r006_glu_transport_t1","r006_glu_transport_t2","r006_glu_transport_t3") else "ordinary"):
        raise CodegenError("Q8 requires one independent ordinary call per program.")
    options=calls[0].get("compile_options")
    expected_keys={"num_warps","num_ctas","num_stages","maxnreg","enable_fp_fusion","enable_static_shared","ptx_options"}
    if calls[0].get('variant') == 'four_rows_native_v1':
        expected_keys.add('consumer_barrier_abi')
    if calls[0].get("variant") in ('r050_projection_consumer_prefetch_v1','r049_glu_consumer_prefetch_v1','r048_glu_larger_tiles_v1','r047_glu_occupancy_v1','r046_glu_staging_v1','q8_r006_consumer_barrier_v3','r041_glu_transport_t3_compact','r041_glu_transport_t3','r038_glu_global_prefetch_v1','r006_glu_persistent_v1','r006_glu_transport_t1','r006_glu_transport_t2','r006_glu_transport_t3'):
        expected_keys.add("consumer_barrier_abi")
        if calls[0].get('variant') in ('r041_glu_transport_t3','r041_glu_transport_t3_compact'):
            from .iq4_q8_static_t3_renderer import ABI, MAXNREG, PTX_OPTIONS
            if (options.get('consumer_barrier_abi') != ABI or options.get('maxnreg') != MAXNREG
                    or options.get('num_warps') != 4 or options.get('ptx_options') != PTX_OPTIONS
                    or calls[0].get('grid') != [17408,1,1]
                    or launch.get('grid') != [17408,1,1]):
                raise CodegenError('Static t3 launch/compile recipe mismatch.')
        elif calls[0].get('variant') in ('r049_glu_consumer_prefetch_v1', 'r050_projection_consumer_prefetch_v1'):
            if calls[0]['variant'] == 'r050_projection_consumer_prefetch_v1':
                from .iq4_q8_projection_consumer_renderer import PTX_OPTIONS, checked_config
                qualification = calls[0]['persistent_row_recipe']['qualification']
                warps, distance, registers, grid = checked_config(qualification, calls[0]['parameters']['prefetch_config'], calls[0]['persistent_row_recipe']['columns'])
            else:
                from .iq4_q8_consumer_prefetch_renderer import PTX_OPTIONS, checked_config
                warps, distance, registers, grid = checked_config(calls[0]['parameters']['prefetch_config'])
            if (options.get('consumer_barrier_abi') != '' or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != registers or options.get('num_stages') != 1
                    or options.get('num_warps') != warps or calls[0].get('prefetch_distance') != distance
                    or calls[0].get('producer_warps') != 0
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R049 consumer prefetch launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r048_glu_larger_tiles_v1':
            from .iq4_q8_larger_tiles_renderer import PTX_OPTIONS, checked_config
            columns, stages, warps, registers, grid = checked_config(calls[0]['parameters']['staging_config'])
            if (options.get('consumer_barrier_abi') != '' or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != registers or options.get('num_stages') != stages
                    or options.get('num_warps') != warps
                    or calls[0].get('columns') != columns
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R048 staging launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r047_glu_occupancy_v1':
            from .iq4_q8_occupancy_renderer import barrier_abi, PTX_OPTIONS, recipe
            params = calls[0]['parameters']
            occupancy = recipe(params['token_rows'], config=params['staging_config'])
            grid = occupancy.max_ctas
            if (options.get('consumer_barrier_abi') != barrier_abi(occupancy.cta_warps, explicit_split=occupancy.explicit_split)
                    or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != occupancy.register_budget
                    or options.get('num_stages') != occupancy.capacity
                    or options.get('num_warps') != occupancy.compile_warps
                    or occupancy.explicit_split and options.get('enable_static_shared') is not False
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R047 occupancy launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r046_glu_staging_v1':
            from .iq4_q8_staging_renderer import ABI, PTX_OPTIONS, checked_config
            transport, stages, registers, grid = checked_config(calls[0]['parameters']['staging_config'])
            if (options.get('consumer_barrier_abi') != ABI or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != registers or options.get('num_stages') != stages
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R046 staging launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r038_glu_global_prefetch_v1':
            from .iq4_q8_global_prefetch_renderer import ABI
            if options.get('consumer_barrier_abi') != ABI:
                raise CodegenError('Static global-prefetch reduction ABI mismatch.')
        elif calls[0].get('variant') == 'r006_glu_persistent_v1' and calls[0].get('constexprs', {}).get('ROWS', 1) > 1:
            from .iq4_q8_persistent_renderer import MULTIROW_ABI
            if options.get('consumer_barrier_abi') != MULTIROW_ABI:
                raise CodegenError('Persistent multirow reduction ABI mismatch.')
        elif options.get("consumer_barrier_abi") not in (('H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v10-bounded-prefetch', 'H003ConsumerPartial-f32-3x32/bar3-count128/v11-bounded-continuous', 'H003ConsumerPartial-f32-3x32/bar3-count128/v8-padding-prefetch', 'H003ConsumerPartial-f32-3x32/bar3-count128/v4-compact-padding', 'H003ConsumerPartial-f32-3x32/bar3-count128/v5-producer64-padding2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v6-dual-independent', 'H003ConsumerPartial-f32-3x32/bar5-count128/v7-named-transport160','H003ConsumerPartial-f32-3x32/bar5-count128/v3-persistent-recycle') if calls[0].get('variant') in ('r038_glu_global_prefetch_v1','r006_glu_persistent_v1','r006_glu_transport_t1','r006_glu_transport_t2','r006_glu_transport_t3') else ('H003ConsumerPartial-f32-3x32/bar5-count128/v2',)):
            raise CodegenError("Consumer barrier ABI mismatch.")
    if not isinstance(options,Mapping) or set(options)!=expected_keys:
        raise CodegenError("Q8 checked compile options missing from native call.")
    call = calls[0]
    if call.get("variant") in ("iq4_q8_glu_wpr_v1", "iq4_q8_glu_wpr_m_v1", "q8_prepare_w8_v1"):
        from . import iq4_q8_glu_wpr_renderer as wpr

        expected = wpr.materialize(call)
        mapping = wpr.recipe(call["family"], call["semantic_attrs"], rows=wpr.token_rows(call)).to_data()
        if (any(call.get(key) != expected[key] for key in (
                "grid", "jit_entry", "jit_module", "constexprs", "logical_static_shared_bytes"))
                or options != expected["compile_options"]
                or tuple(launch.get("grid", ())) != tuple(expected["grid"])
                or launch.get("launch_recipe") != mapping
                or launch.get("num_warps") != options["num_warps"]
                or launch.get("maxnreg") != options["maxnreg"]
                or launch.get("enable_static_shared") is not False):
            raise CodegenError("Warp-per-row Q8 launch recipe differs from the qualified schedule.")
        launch["compile_options"] = dict(options)
        return
    if call.get("variant") == "warp_row_m_v1":
        from . import iq4_q8_warp_row_renderer as warp_row

        expected = warp_row.materialize(call)
        if (any(call.get(key) != expected[key] for key in (
                "grid", "jit_entry", "jit_module", "constexprs", "logical_static_shared_bytes"))
                or options != expected["compile_options"]
                or launch.get("grid") != expected["grid"]
                or launch.get("launch_recipe") != call["parameters"]["task_mapping"]
                or call.get("dynamic_shared_bytes") != 0):
            raise CodegenError("warp_row_m_v1 ordinary launch recipe mismatch.")
    if calls[0].get("variant") == "warp_row_v1":
        from flagmega.ir.launch_recipe import TaskLaunchRecipe
        from .iq4_q8_warp_row_renderer import JIT_MODULE, PTX_OPTIONS

        call = calls[0]
        c = call["constexprs"]
        prepare = call["family"] == "q8_1_prepare"
        work, tile = (c.get("ROWS", 1) * (c["K"] // 32), c["NUM_WARPS"]) if prepare else (
            c["N"], c["ROWS_PER_WARP"] * c["NUM_WARPS"])
        recipe = TaskLaunchRecipe(work, tile, "ordinary")
        grid = list(recipe.grid_upper_bound)
        if (call["jit_module"] != JIT_MODULE
                or call["jit_entry"] != ("q8_prepare_warp_row" if prepare else "iq4_q8_gemv_warp_row")
                or call["grid"] != grid or launch.get("grid") != grid
                or launch.get("launch_recipe") != recipe.to_data()
                or options["num_warps"] != c["NUM_WARPS"]
                or options["num_ctas"] != 1 or options["num_stages"] != 1
                or options["enable_fp_fusion"] or options["enable_static_shared"]
                or options["ptx_options"] != PTX_OPTIONS
                or call["logical_static_shared_bytes"] != 0 or call["dynamic_shared_bytes"] != 0):
            raise CodegenError("warp_row_v1 ordinary launch recipe mismatch.")
    if calls[0].get("variant") == "lm_head_warp_row_v1":
        call = calls[0]
        from .iq4_q8_lm_head_renderer import compile_options, JIT_ENTRY, JIT_MODULE

        if (call["jit_module"] != JIT_MODULE or call["jit_entry"] != JIT_ENTRY
                or call["grid"] != launch.get("grid")
                or call["logical_static_shared_bytes"] != 0 or call["dynamic_shared_bytes"] != 0
                or options != compile_options(call["constexprs"]["NUM_WARPS"], options["maxnreg"])):
            raise CodegenError("Warp-row LM-head launch/compile recipe mismatch.")
    if calls[0].get("variant") == "lm_head_warp_row_m_v1":
        from dataclasses import replace
        from .iq4_q8_lm_head_renderer import JIT_MODULE, MULTIROW_CONFIG, task_mapping
        from flagmega.ir.launch_recipe import TaskLaunchRecipe

        call = calls[0]
        c = call["constexprs"]
        config = replace(MULTIROW_CONFIG, warps=options["num_warps"], registers=options["maxnreg"])
        recipe = task_mapping(c["N"], config.warps, variant=call["variant"])
        grid = list(TaskLaunchRecipe.from_data(recipe).grid_upper_bound)
        if (call["jit_module"] != JIT_MODULE or call["jit_entry"] != config.jit_entry
                or not 2 <= c["ROWS"] <= 6 or c["MODE"] != 0
                or c != {"N": c["N"], "K": c["K"], "ROWS": c["ROWS"], "MODE": 0,
                         **config.constexprs()}
                or call["grid"] != grid or launch.get("grid") != grid
                or launch.get("launch_recipe") != recipe
                or launch.get("num_warps") != config.warps
                or launch.get("maxnreg") != config.registers
                or launch.get("enable_static_shared") is not bool(config.shared_bytes)
                or call["logical_static_shared_bytes"] != config.shared_bytes
                or call["dynamic_shared_bytes"] != 0 or options != config.options()):
            raise CodegenError("Multi-row LM-head launch/compile recipe mismatch.")
    # A transport lowering may tighten the accepted per-node register upper
    # bound. Keep the selected native call and generated program in agreement.
    if calls[0].get('variant') in ('r050_projection_consumer_prefetch_v1','r049_glu_consumer_prefetch_v1','r048_glu_larger_tiles_v1','r047_glu_occupancy_v1', 'r046_glu_staging_v1'):
        if type(launch.get('maxnreg')) is not int or options['maxnreg'] > launch['maxnreg']:
            raise CodegenError('R046 register budget exceeds TIR upper bound.')
        launch['maxnreg'] = options['maxnreg']
    if calls[0].get('variant') in ('r041_glu_transport_t3_compact', 'r041_glu_transport_t3', 'r006_glu_transport_t3', 'r038_glu_global_prefetch_v1') and options.get('maxnreg') in (40,48,56,64):
        if type(launch.get('maxnreg')) is not int or options['maxnreg'] > launch['maxnreg']:
            raise CodegenError("Transport register budget exceeds TIR upper bound.")
        launch['maxnreg'] = options['maxnreg']
    if calls[0].get('variant') in ('q8_r003_v2', 'r040_q8_prepare_rows_v1', 'r040_down_pair_columns_v1'):
        constants = calls[0].get('constexprs', {})
        rows = constants.get('ROWS', 1)
        if (calls[0].get('variant') == 'r040_q8_prepare_rows_v1'
                and calls[0].get('jit_entry') != 'q8_prepare_rows'):
            raise CodegenError('R040 parallel Q8 prepare entry differs from the qualified schedule.')
        if (calls[0].get('variant') == 'r040_down_pair_columns_v1'
                and constants != {'N':5120, 'K':17408, 'ROWS':5, 'MODE':0, 'COLS':2}):
            raise CodegenError('R040 down pair differs from the qualified schedule.')
        if calls[0].get('jit_entry') == 'q8_prepare_rows':
            if (calls[0].get('variant') != 'r040_q8_prepare_rows_v1'
                    or calls[0].get('family') != 'q8_1_prepare'
                    or type(rows) is not int or not 1 < rows <= 5
                    or type(constants.get('K')) is not int or constants['K'] % 128
                    or set(constants) != {'K', 'ROWS'}
                    or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_prepare_rows'
                    or calls[0].get('grid') != [rows * (constants['K'] // 128), 1, 1]):
                raise CodegenError('R040 parallel Q8 prepare differs from the qualified schedule.')
            if launch.get('grid') != calls[0]['grid']:
                raise CodegenError('R040 parallel Q8 prepare launch does not cover every token row.')
        if type(rows) is int and 1 < rows <= 5 and 'MODE' in constants:
            if calls[0].get('variant') == 'r040_down_pair_columns_v1':
                if (calls[0].get('family') != 'iq4_q8_projection'
                        or calls[0].get('jit_entry') != 'dp4a_pair_columns'
                        or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_pair_columns'
                        or constants != {'N':5120, 'K':17408, 'ROWS':5, 'MODE':0, 'COLS':2}
                        or calls[0].get('grid') != [2560,1,1]
                        or launch.get('grid') != [2560,1,1]):
                    raise CodegenError('R040 down pair differs from the qualified schedule.')
                budget = 80
            elif calls[0].get('jit_entry') == 'dp4a_two_columns':
                # A separate exact contract for R039; the accepted four-column
                # contract and its register upper bound remain intact.
                if (constants.get('COLS') != 2 or constants['MODE'] not in (0, 2)
                        or constants['K'] == 17408
                        or constants['N'] * (constants['K'] // 256) * 34 >= 2147483648
                        or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_multi_column'):
                    raise CodegenError('R039 two-column Q8 differs from the qualified schedule.')
                budget = 56
            else:
                budget = 80 if constants.get('COLS') == 4 else 80 if constants['MODE'] == 1 else 80 if constants['K'] == 17408 else 56
                if 'COLS' in constants and (constants['COLS'] != 4 or constants['MODE'] not in (0, 2)
                        or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_multi_column'):
                    raise CodegenError('Multi-column Q8 differs from the qualified schedule.')
            if (options['maxnreg'] != budget or type(launch.get('maxnreg')) is not int
                    or budget > launch['maxnreg']):
                raise CodegenError("Multirow Q8 register budget exceeds TIR upper bound or differs from qualified budget.")
            launch['maxnreg'] = budget
    if calls[0].get('variant') == 'four_rows_native_v1':
        c = calls[0]['constexprs']
        if (c.get('ROWS') != 4 or c.get('COLS') != 2 or c.get('MODE') != 0
                or calls[0]['grid'] != [c['N'] // 2, 1, 1]
                or launch['grid'] != [c['N'] // 2, 1, 1]
                or options['maxnreg'] != 80 or options['num_warps'] != 4
                or options['ptx_options'] != '--minnctapersm=6'):
            raise CodegenError('Four-row native consumer launch recipe mismatch.')
    if calls[0].get('variant') == 'four_rows_native_v2':
        from .iq4_q8_four_rows_renderer import V2_STATIC_SHARED_BYTES, v2_parameters
        from flagmega.ir.launch_recipe import TaskLaunchRecipe

        params = v2_parameters(calls[0]['family'])
        mapping = TaskLaunchRecipe(5120, 1, 'ordinary')
        grid = list(mapping.grid_upper_bound)
        if (calls[0]['constexprs'] != {'N': 5120, 'K': 17408, 'ROWS': 4, 'MODE': 0, 'COLS': 1}
                or calls[0]['grid'] != grid or launch.get('grid') != grid
                or launch.get('launch_recipe') != mapping.to_data()
                or calls[0]['logical_static_shared_bytes'] != V2_STATIC_SHARED_BYTES
                or any(options[key] != params[key] for key in expected_keys)
                or type(launch.get('maxnreg')) is not int or launch['maxnreg'] < params['maxnreg']):
            raise CodegenError('Four-row v2 consumer launch recipe mismatch.')
        launch['maxnreg'] = params['maxnreg']
    from . import iq4_q8_mlp_down_renderer as down
    if call.get("variant") in down.ALL_VARIANTS:
        family = call["family"]
        rows = call.get("constexprs", {}).get("ROWS", 1)
        params = down.parameters(family, rows)
        mapping = down.recipe(family, rows)
        entry, constants = down.kernel_entry(family, rows)
        if (call["variant"] != down.variant_for(family, rows)
                or call.get("jit_entry") != entry
                or call.get("constexprs") != constants
                or call.get("grid") != list(mapping.grid_upper_bound)
                or launch.get("grid") != list(mapping.grid_upper_bound)
                or launch.get("launch_recipe") != mapping.to_data()
                or call.get("logical_static_shared_bytes") != down.static_shared_bytes(family, rows)
                or any(options[key] != params[key] for key in expected_keys)):
            raise CodegenError("SM120 MLP down launch/compile recipe mismatch.")
        budgets = down.DOWN_BUDGETS if rows == 1 else down.DOWN_MULTIROW_BUDGETS
        if family == "iq4_q8_projection" and launch.get("maxnreg") in budgets:
            options = {**options, "maxnreg": launch["maxnreg"]}
    for key in ("num_warps","maxnreg","enable_static_shared"):
        if key not in launch or type(launch[key]) is not type(options[key]) or launch[key]!=options[key]:
            raise CodegenError(f"Q8 program option differs from selected call: {key}.")
    launch["compile_options"]=dict(options)


def _cooperative_calls(selected, segment, pipeline):
    """Adapt the checked native calls to virtual CTA tiles of one launch."""
    from ast import literal_eval

    prepares = [call for call in selected.values() if call['family'] == 'q8_1_prepare']
    projections = [call for call in selected.values() if call['family'] in {'iq4_q8_projection', 'iq4_q8_glu'}]
    glu = [call for call in projections if call['family'] == 'iq4_q8_glu']
    if (len(prepares) != 5 or len(projections) != 5 or len(glu) != 1
            or sum(bool(call.get('native_model_coarse')) for call in selected.values()) != 1
            or any(call['variant'] != 'q8_r003_v2' or call['constexprs']['ROWS'] != 4 for call in prepares)
            or any(call['variant'] != ('r038_glu_global_prefetch_v1' if call in glu else 'four_rows_native_v1')
                   or call['constexprs']['ROWS'] != 4 for call in projections)
            or any(call['internal_grid_barriers'] or 'grid_sync' in call.get('facts', {}).get('requires', ())
                   for call in selected.values())):
        raise CodegenError('Cooperative GDN requires the qualified four-row Q8 and native GDN calls.')
    if (pipeline is None or [stage['call'] for stage in pipeline['stages']] != [glu[0]['call']]
            or pipeline['handoffs'] or pipeline['auxiliary_events']
            or glu[0]['pipeline_commits_per_invocation'] != 0 or not glu[0]['no_shared_staging']):
        raise CodegenError('Cooperative GDN can only replace the independent R038 L2 prefetch role.')

    tasks = {call['call']: call['grid'][0] for call in prepares + projections}
    tasks[glu[0]['call']] = glu[0]['constexprs']['N']
    projection_ids = {call['call'] for call in projections}
    projections_by_prepare = {call['call'] + '.q8_prepare': call for call in projections}
    glu_id = glu[0]['call']
    projected_arguments = {}
    for event in segment:
        if event.get('call') not in projection_ids:
            continue
        call_id = event['call']
        args = event['arguments']
        if call_id == glu_id:
            if event['kind'] != 'pipeline_kernel_call' or event['trip_scoped_dynamic'] or event['trip_scoped_pipe']:
                raise CodegenError('Cooperative GDN requires one complete R038 consumer invocation.')
            endpoint_count = len(glu[0]['pipeline_consumer_parameters'])
            args = args.split(', ', endpoint_count)[endpoint_count]
        projected_arguments[call_id] = args
    for call in prepares + projections:
        selected[call['call']] = {**call, 'cooperative_tile': True}
        if call['variant'] == 'four_rows_native_v1':
            ptx = literal_eval(call['native_ptx'])
            if '%ctaid.x' not in ptx or '%nctaid' in ptx:
                raise CodegenError('Four-row native PTX does not expose its one-dimensional CTA tile.')
            selected[call['call']]['native_ptx'] = repr(ptx.replace('%ctaid.x', '$5'))
    selected[glu_id]['bounded_prefetch'] = False

    events = []
    for event in segment:
        if event['kind'] == 'barrier' and event.get('scope') in {'grid', 'block'}:
            continue  # Every previous tile already has full-grid publication.
        if event['kind'] == 'drain':
            if not set(event['endpoints']) <= set(pipeline['consumer_endpoints']):
                raise CodegenError('Cooperative GDN cannot drop a foreign pipeline drain.')
            continue
        if (event['kind'] not in {'tir.kernel_call', 'pipeline_kernel_call'}
                or event.get('barrier_scope') == 'device'):
            raise CodegenError('Cooperative GDN requires straight-line chip-local effects.')
        call_id = event['call']
        event = {**event, 'kind': 'tir.kernel_call', 'barrier_before': False}
        if call_id == glu_id:
            event.update(symbol=glu[0]['symbol'], arguments=projected_arguments[glu_id])
        if call_id in tasks:
            event['cooperative_tasks'] = tasks[call_id]
            event['participation_active'] = 'True'
        elif not selected[call_id].get('native_model_coarse'):
            active = event.get('participation_active', 'True')
            event['participation_active'] = (
                'tl.program_id(0) == 0' if active == 'True' else f'(tl.program_id(0) == 0) & ({active})')
        if selected[call_id]['family'] == 'q8_1_prepare':
            # Prepare's typed result is the next projection's sole Q8 source.
            prepare = selected[call_id]
            projection = projections_by_prepare.get(call_id)
            if projection is None or projection['pointers'][0] != prepare['pointers'][1]:
                raise CodegenError('Cooperative prefetch is not bound to the prepared Q8 result.')
            projection_id = projection['call']
            cols = projection['constexprs'].get('COLS', 1)
            selected[projection_id]['prefetch_weights'] = dict(
                weights=projection['pointers'][1:3 if projection_id == glu_id else 2],
                cols=cols, row_bytes=136 * (projection['constexprs']['K'] // 256),
                n=projection['constexprs']['N'],
            )
            event['cooperative_prefetch'] = dict(
                symbol=projection['symbol'] + '__prefetch', arguments=projected_arguments[projection_id])
        events.extend((event, {'kind': 'barrier', 'scope': 'grid', 'reason': 'cooperative_publication'}))
    return events


def _describe_program_partition(module, raw, descriptor, *, function_name=None, complete_scope=True):
    """Project an already verified partition in its actual function scope."""
    function_name = module.entry if function_name is None else function_name
    from flagmega.codegen.triton.program_dependencies import verify_program_dependencies, elide_completed_device_barriers
    from flagmega.ir.program_order import program_stream_indices, program_ancestors
    streams = program_stream_indices(raw, policy=module.metadata.get(
        "kernel_program_stream_policy", "minimum_chains_v1"))
    if streams is not None:
        external_writes, device_completion, accesses = verify_program_dependencies(
            module, raw, descriptor["runtime_binding"], with_accesses=True)
    if (
        not isinstance(raw, (tuple, list))
        or not raw
        or any(
            not isinstance(p, Mapping) or not isinstance(p.get("calls"), (tuple, list)) or not p["calls"] for p in raw
        )
    ):
        raise CodegenError("Kernel program cuts must be non-empty mappings with calls.")
    complete_entry = len(raw) == 1 and complete_scope
    events = descriptor["entry_events"]
    control_events = {"barrier", "drain", "handoff"}
    if any(e["kind"] not in control_events | {"tir.kernel_call", "pipeline_kernel_call", "function_call", "loop"}
           for e in events):
        raise CodegenError("Kernel program cuts require complete executable entry regions.")
    if not complete_entry and any(e["kind"] == "handoff" for e in events):
        raise CodegenError("Kernel program cuts cannot cross a root handoff without an inter-program lifetime ABI.")
    root_calls = [_entry_item_id(e, function_name) for e in events if e["kind"] not in control_events]
    flat = [str(c) for request in raw for c in request["calls"]]
    if flat != root_calls or len(flat) != len(set(flat)):
        raise CodegenError(
            "Kernel program calls must exactly partition executable entry calls in their original order."
        )
    calls = {str(c["call"]): c for c in descriptor["render_calls"]}
    schedule = module.metadata.get("q8_schedule")
    vectorized = ()
    if schedule is not None:
        vectorized = tuple(schedule.get("vectorized_calls", ()))
        if (set(schedule) != {"requested", "resolved", "vectorized_calls"}
                or schedule["requested"] not in ("legacy", "vectorized")
                or schedule["resolved"] != ("vectorized" if vectorized else "legacy")
                or (vectorized and schedule["requested"] != "vectorized")
                or len(set(vectorized)) != len(vectorized)):
            raise CodegenError("The requested and resolved Q8_0 schedules disagree.")
    if vectorized:
        from flagmega.ir import verify_buffer_plan
        if module.metadata.get("tokens_per_call") != 1:
            raise CodegenError("Vectorized Q8_0 requires batch-one decode.")
        buffer_plan = verify_buffer_plan(module)
    vectorized_set = set(vectorized)
    seen_vectorized = []
    definitions = {str(d["function"]): d for d in descriptor["device_functions"]}
    programs = []
    launches = []
    cursor = 0
    symbols = set()
    device_channels = {}
    for request in raw:
        from flagmega.rules.ntt.mtp4_gdn_cooperative import verify_cooperative_request
        cooperative = verify_cooperative_request(module, request)
        symbol = request["symbol"]
        warps = request["num_warps"]
        if (
            not _valid_symbol(symbol)
            or symbol in symbols
            or type(warps) is not int
            or warps not in (1, 2, 4, 8, 16, 32)
        ):
            raise CodegenError("Kernel program symbols/num_warps are invalid.")
        symbols.add(symbol)
        grid = list(request.get("grid", descriptor["grid"]))
        segment = []
        remaining = len(request["calls"])
        while remaining:
            event = events[cursor]
            cursor += 1
            segment.append(event)
            remaining -= event["kind"] not in control_events
        # Drains use the preceding call's pipe instances. Keep them with
        # that call so their endpoint pointers never escape its kernel.
        while cursor < len(events) and events[cursor]["kind"] == "drain":
            segment.append(events[cursor])
            cursor += 1
        if len(programs) == len(raw) - 1:
            segment.extend(events[cursor:])
            cursor = len(events)
        segment = _incoming_completion(segment)
        completion_elisions = []
        if streams is not None:
            segment, completion_elisions = elide_completed_device_barriers(
                segment, symbol, raw, accesses, device_completion)
            segment = _incoming_completion(segment)
        if grid == [1, 1, 1] and request.get('program_kind') == 'ordinary' and len(request['calls']) > 1:
            # A chip-scoped hazard within a single-CTA launch only needs a
            # CTA rendezvous. Device-scoped barriers still order peer access.
            for event in segment:
                if event['kind'] == 'barrier' and event['scope'] == 'grid':
                    event['scope'] = 'block'
        selected = {}
        used_functions = {}
        visited_events = []

        def visit(local_events, *, selected=selected, used_functions=used_functions, visited_events=visited_events):
            for event in _events(local_events):
                visited_events.append(event)
                if event["kind"] in {"tir.kernel_call", "pipeline_kernel_call"}:
                    selected[event["call"]] = calls[event["call"]]
                elif event["kind"] == "function_call":
                    name = str(event["callee"])
                    if name in used_functions:
                        continue
                    definition = definitions[name]
                    used_functions[name] = definition
                    schedule = definition["schedule"]
                    visit(schedule["consumer_events"])

        visit(segment)
        for call_id in selected.keys() & vectorized_set:
            call = selected[call_id]
            _verify_q8_k256_views(call, descriptor, buffer_plan)
            selected[call_id] = {**call, "q8_schedule": "vectorized"}
            seen_vectorized.append(call_id)
        from flagmega.codegen.triton.pipeline_programs import project_pipeline_schedule
        pipeline = project_pipeline_schedule(module, descriptor["pipeline_schedule"], segment,
                                             complete_entry=complete_entry)
        if cooperative:
            if streams is not None or used_functions:
                raise CodegenError('Cooperative GDN requires one serial program over leaf calls.')
            segment = _cooperative_calls(selected, segment, pipeline)
            visited_events = segment
            pipeline = None
        mesh_context = {}
        if 'execution_mesh' in request:
            from flagmega.codegen.triton.tir_package import _mesh_context, _attach_grid_barrier_axis_groups
            mesh_context = _mesh_context(request['data_placement'])
            mesh_context.update(distributed_entry=True, use_tle=True,
                                dynamic_execution=cooperative or request['execution_mesh']['kind'] == 'dynamic')
            # Scope the rendezvous to the events reached by this program.
            mesh_context['grid_barrier_axis_groups'] = _attach_grid_barrier_axis_groups(
                visited_events, None, mesh_context)
        task_owner = None if cooperative else _task_owner_partition(
            request, {**descriptor, **mesh_context}, list(selected.values()), events=segment)
        attention_head_mesh = bool(task_owner and "attention_writers" in task_owner)
        if attention_head_mesh:
            # The event verifier proved this call follows the full-grid
            # barrier. Only the combine invocation is predicated.
            segment[-1]["participation_active"] = "_flagmega_task_index == 0"
        completes_device = streams is not None and device_completion[symbol]
        if completes_device:
            segment.append({"kind": "barrier", "scope": "device", "reason": "program_device_completion"})
        device_channels[symbol] = completes_device or any(
            e["kind"] == "barrier" and e.get("scope") == "device"
            or e.get("barrier_before") and e.get("barrier_scope") == "device" for e in visited_events)
        if any(warps < int(c.get("parameters", {}).get("compute_num_warps", 1)) for c in selected.values()):
            raise CodegenError("Kernel program warp count is below a selected callee requirement.")
        synchronized = any(
            (e["kind"] == "barrier" and e.get("scope") in {"grid", "device"})
            or (e.get("barrier_before") and e.get("barrier_scope") in {"grid", "device"})
            for e in visited_events
        )
        synchronized |= any(
            int(c.get("facts", {}).get("internal_grid_barriers", 0)) > 0
            or "grid_sync" in c.get("facts", {}).get("requires", ())
            for c in selected.values()
        )
        synchronized |= completes_device
        if not cooperative and ('launch_recipe' in request or task_owner and any(c['family'] == 'block_fp8' for c in selected.values())) and synchronized:
            raise CodegenError('Independent dynamic tiles cannot contain grid/device waits.')
        if 'requires_grid_wide_sync' in request and request['requires_grid_wide_sync'] != bool(synchronized):
            raise CodegenError('Program requires_grid_wide_sync differs from its internal barriers.')
        launch = {
            "symbol": symbol,
            "grid": grid,
            "num_warps": warps,
            "dynamic_argument_indices": list(descriptor["dynamic_argument_indices"]),
            "requires_grid_wide_sync": bool(synchronized),
            "calls": list(request["calls"]),
            **({key: plain_package_value(request[key]) for key in ('execution_mesh', 'program_kind', 'data_placement')}
               if 'execution_mesh' in request else {}),
            **({'launch_recipe': plain_package_value(request['launch_recipe'])} if 'launch_recipe' in request else {}),
            **({'maxnreg': request['maxnreg']} if 'maxnreg' in request else {}),
            **({'enable_static_shared': request['enable_static_shared']} if 'enable_static_shared' in request else {}),
            **({"task_owner_partition": task_owner} if task_owner else {}),
            **({"depends_on": list(request["depends_on"]), "stream_index": streams[symbol],
                "external_writes": list(external_writes[symbol]),
                "device_completion": bool(completes_device)} if streams is not None else {}),
        }
        if synchronized and any("routed_grid" in c for c in selected.values()):
            raise CodegenError("Routed expert launches publish through program completion.")
        if not cooperative:
            _q8_program_options(list(selected.values()), launch)
        launches.append(launch)
        inline_function = None
        if any(c.get('facts', {}).get('warp_specialized_entry') for c in selected.values()) and used_functions:
            # Native warp specialization must be lowered in the kernel entry,
            # including through an ordinary distributed ABI wrapper.
            if len(used_functions) != 1:
                raise CodegenError('Warp-specialized entries require one direct inline function boundary.')
            inline_function = next(iter(used_functions))
        templates = {}
        whole_head_cta = any(call.get("whole_head_cta") for call in selected.values())
        if attention_head_mesh:
            families = {(call["family"], call["variant"]) for call in selected.values()}
            templates["kernel_templates"] = tuple(
                template
                for spec, template in zip(descriptor["kernel_template_specs"], descriptor["kernel_templates"],
                                          strict=True)
                if (spec["kernel"], spec["variant"]) in families
            )
            if module.metadata.get("paged_attention_kv_lookahead") is True:
                templates["paged_attention_kv_lookahead"] = True
        if task_owner and (whole_head_cta or any(call["family"] == "fp32_router_logits" for call in selected.values())):
            callee, = selected.values()
            # These standalone entries use a family-specific task count.
            # Dense GEMV templates interpret it as an output tile schedule.
            template, = (
                template
                for spec, template in zip(descriptor["kernel_template_specs"], descriptor["kernel_templates"],
                                          strict=True)
                if (spec["kernel"], spec["variant"]) == (callee["family"], callee["variant"])
            )
            templates["kernel_templates"] = (template,)
        if whole_head_cta:
            mesh_context["single_owner_cta_tasks"] = True
            templates.update(gdn_helper_variant="persistent", shared_silu=True)
        programs.append(
            {
                "symbol": symbol,
                "num_warps": warps,
                "entry_events": segment,
                **({key: request[key] for key in ("grid", "maxnreg", "enable_static_shared", "requires_grid_wide_sync", "depends_on", "program_kind") if key in request}),
                "render_calls": list(selected.values()),
                "device_functions": list(used_functions.values()),
                "pipeline_schedule": pipeline,
                **({"tasks_per_owner": task_owner["tasks_per_owner"]} if task_owner else {}),
                **({"attention_head_mesh": True} if attention_head_mesh else {}),
                "completed_device_barriers": completion_elisions,
                **({"cooperative_gdn": True} if cooperative else {}),
                **({'mesh_context': mesh_context} if mesh_context else {}),
                **({'entry_inline_function': inline_function} if inline_function else {}),
                **templates,
            }
        )
    if streams is not None:
        ancestors = program_ancestors(raw)
        for index, request in enumerate(raw):
            if device_channels[request["symbol"]] and any(
                device_channels[previous["symbol"]] and previous["symbol"] not in ancestors[request["symbol"]]
                for previous in raw[:index]
            ):
                raise CodegenError("Unordered device rendezvous require distinct distributed synchronization channels.")
    if tuple(seen_vectorized) != vectorized:
        raise CodegenError("Vectorized Q8_0 schedule differs from its ordered launch bindings.")
    from flagmega.codegen.triton.function_programs import project_function_programs, KERNEL_PROGRAM_FUNCTION_SCHEMA
    has_mesh = any('execution_mesh' in p for p in raw)
    if has_mesh and not all('execution_mesh' in p for p in raw):
        raise CodegenError('Mesh program plans require complete mesh contracts.')
    expert_bank = module.metadata.get("expert_bank") is not None
    shared = streams is not None and (not has_mesh or expert_bank) and project_function_programs(
        module, descriptor, programs, launches)
    if expert_bank and not shared:
        raise CodegenError("Expert bank programs require a verified function projection and dependency DAG.")
    if any(p.get("tasks_per_owner", 1) > 1 and p.get("scoped_entry_arguments") for p in programs):
        raise CodegenError("Task-to-owner programs cannot share writable CTA-private entry frames.")
    result = {"kernel_program_schema": KERNEL_PROGRAM_MESH_DAG_SCHEMA if has_mesh and streams is not None else
            KERNEL_PROGRAM_MESH_SCHEMA if has_mesh else KERNEL_PROGRAM_FUNCTION_SCHEMA if shared else
            KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA if streams is not None else KERNEL_PROGRAM_SCHEMA,
            "kernels": launches, "programs": programs,
            **({"q8_schedule": plain_package_value(schedule)} if schedule is not None else {})}
    if module.metadata.get('continuous_iq4_stream') is True:
        from .continuous_iq4_stream import fuse_programs
        result = fuse_programs(module, result)
    return result


def verify_q8_schedule_export(manifest, module, records):
    """Re-derive the schedule and exact Q8 sources from the final typed IR."""
    from .renderer import RENDERER_VERSION
    from .tir_package import describe_tir_package, prepare_tir_package, render_tir_package

    codegen = manifest["codegen"]
    schedule = plain_package_value(module.metadata.get("q8_schedule"))
    if (schedule is None or schedule != manifest.get("metadata", {}).get("q8_schedule")
            or schedule != codegen.get("q8_schedule")
            or codegen.get("renderer") != RENDERER_VERSION):
        raise ArtifactError("Artifact Q8_0 schedule does not match its final IR or renderer.")
    try:
        descriptor = describe_tir_package(module, specialize_readonly_layout=True)
    except (CodegenError, IRVerificationError) as error:
        raise ArtifactError(f"Cannot rederive the exported Q8_0 schedule. {error}") from error
    if (descriptor.get("q8_schedule") != schedule
            or plain_package_value(descriptor.get("kernels")) != codegen.get("kernels")):
        raise ArtifactError("Artifact Q8_0 launch geometry differs from its final IR.")
    launches = {}
    for launch in descriptor["kernels"]:
        launches.setdefault(launch.get("entry_symbol", launch["symbol"]), []).append(launch)
    hashes = {record["symbol"]: record["source_sha256"] for record in records}
    programs = [program for program in descriptor["programs"]
                if any(call.get("weight_encoding") == "Q8_0" and call["family"] == "block_fp8"
                       for call in program["render_calls"])]
    prepared = prepare_tir_package({**descriptor, "programs": programs}, RENDERER_VERSION)
    for program in prepared["programs"]:
        symbol = program["symbol"]
        invocations = launches[symbol]
        context = {**prepared, "programs": (program,), "kernels": invocations,
                   "source_invocations": tuple(invocations)}
        source = render_tir_package(context, RENDERER_VERSION)
        if hashlib.sha256(source.encode("utf-8")).hexdigest() != hashes.get(symbol):
            raise ArtifactError(f"Artifact Q8_0 source differs from the resolved schedule for {symbol}.")


def verified_option_programs(codegen, kernels, module):
    """Reload options by rebuilding the authoritative typed package, losslessly."""
    from flagmega.runtime.kernel_programs import _verify_source_program_literals
    from flagmega.codegen.triton.tir_package import describe_tir_package
    from flagmega.errors import ArtifactError
    from flagmega.rules.ntt.r004_gdn_phase_bindings import _same_contract
    expected=describe_tir_package(module)
    raw=codegen.get('kernels')
    if (not isinstance(raw,(list,tuple)) or len(raw)!=len(kernels)
            or expected.get('kernel_program_schema')!=codegen.get('kernel_program_schema')
            or not _same_contract(raw,plain_package_value(expected.get('kernels')))):
        raise ArtifactError('Program options/resources differ from the rebuilt typed package.')
    _verify_source_program_literals(codegen,raw,kernels)
    return tuple({**s,'grid':tuple(s['grid']),'dynamic_argument_indices':tuple(s['dynamic_argument_indices'])} for s in raw)


def verified_phase_programs(codegen, kernels, module):
    from flagmega.rules.ntt.r004_gdn_phase_bindings import verify_phase_runtime_binding, PROGRAM_SCHEMA, DYNAMIC_ROOTS
    from flagmega.errors import ArtifactError, IRSchemaError
    try:
        verify_phase_runtime_binding(codegen['runtime_binding'])
    except (IRSchemaError,KeyError) as error:
        raise ArtifactError(str(error)) from error
    if codegen.get('kernel_program_schema')!=PROGRAM_SCHEMA or tuple(codegen.get('dynamic_argument_indices',()))!=tuple(codegen['runtime_binding']['root_dynamic_indices']):
        raise ArtifactError('Phase module dynamic projection/schema differs from interface v4.')
    specs=verified_option_programs(codegen,kernels,module)
    from flagmega.codegen.triton.tir_package import describe_tir_package
    rebuilt=describe_tir_package(module)
    if any(plain_package_value(codegen.get(k)) != plain_package_value(rebuilt.get(k))
           for k in ('runtime_binding','phase_cache_key','phase_interface','phase_variants','plan_body_sha256','delta_sha256')):
        raise ArtifactError('Phase roots/interface/source-toolchain cache identity differs from typed package.')
    if any(s.get('stream_index')!=0 or s.get('requires_grid_wide_sync') is not False
           or s.get('program_kind')!='ordinary' or 'enable_static_shared' not in s for s in specs):
        raise ArtifactError('Phase entries require explicit serial ordinary options.')
    return specs
