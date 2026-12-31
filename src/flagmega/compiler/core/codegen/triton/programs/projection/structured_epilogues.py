# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structured epilogues."""

from collections import Counter

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.formats.q8_0.schedule import verify_vectorized_q8_views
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
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


def _verify_q8_k256_views(call, descriptor, plan):
    verify_vectorized_q8_views(call, descriptor["runtime_binding"], plan, descriptor["target_architecture"])


def _hc_single_call(program):
    if (
        program is None
        or program.get("pipeline_schedule")
        or program["device_functions"]
        or len(program["render_calls"]) != 1
        or len(program["entry_events"]) != 1
    ):
        return None
    (event,) = program["entry_events"]
    (call,) = program["render_calls"]
    if (
        event["kind"] != "tir.kernel_call"
        or event["call"] != call["call"]
        or event.get("barrier_before")
        or event.get("participation_active") != "True"
    ):
        return None
    scoped = {v["name"] for v in program.get("scoped_entry_arguments", ())}
    if scoped:
        import ast

        arguments = ast.parse(f"_({event['arguments']})", mode="eval")
        if any(isinstance(node, ast.Name) and node.id in scoped for node in ast.walk(arguments)):
            return None
    return call


def _hc_static_view(binding, buffers):
    abi = binding["abi"]
    view = buffers.get(binding["actual"])
    if (
        view is None
        or not view.mem_span.absolute_start.is_fixed
        or not view.mem_span.size.is_fixed
        or "view_byte_offset" in abi
        or abi.get("pool_scope_stride_bytes")
        or abi.get("owner_count") != 1
        or abi.get("placement_owner_count") != 1
    ):
        return None
    return view


def _hc_buffers(call, side):
    return (buffer for group in call.get(side, ()) for buffer in group["buffers"])


def _hc_same_value(left, right):
    return (
        left.mem_span.buffer.id == right.mem_span.buffer.id
        and left.offset == right.offset
        and left.mem_span.nbytes == right.mem_span.nbytes
    )


def _hc_overlaps(left, right):
    return (
        left.storage == right.storage
        and left.offset < right.offset + right.mem_span.nbytes
        and right.offset < left.offset + left.mem_span.nbytes
        and (left.mem_span.buffer.memory_space != "external" or left.mem_span.buffer.id == right.mem_span.buffer.id)
    )


def _hc_available_earlier(view, start, elided, allocations):
    """Prove an earlier write against allocator reuse within the function pool."""
    physical = view.mem_span.buffer
    if physical.live_start is None:
        return physical.role == "function_result"
    return all(
        other.id in elided
        or other.memory_space != physical.memory_space
        or other.live_start is not None
        and (other.live_end < start or other.live_start > physical.live_start)
        or other.start.is_fixed
        and other.size.is_fixed
        and (other.offset + other.nbytes <= view.offset or view.offset + view.mem_span.nbytes <= other.offset)
        for other in allocations
    )


def _hc_arguments(program, call):
    # The source event already resolved the typed bindings in this function
    # frame. Split the rendered argument list without interpreting its pointers.
    import ast

    source = f"_({program['entry_events'][0]['arguments']})"
    arguments = ast.parse(source, mode="eval").body.args
    return dict(zip(call["arguments"], (ast.get_source_segment(source, a) for a in arguments), strict=True))


def _hc_epilogue_program(program, call, consumer, epilogue, **metadata):
    from flagmega.compiler.core.codegen.triton.tir_package import _substitute

    arguments = _hc_arguments(program, call)
    extra = _hc_arguments(consumer, epilogue)
    names = {}
    for formal, expression in extra.items():
        if formal in arguments and arguments[formal] != expression:
            name = f"_hc_epilogue_{len(arguments)}"
            while name in arguments or name in extra:
                name += "_"
            names[formal] = name
        arguments[names.get(formal, formal)] = expression
    for key, fields in metadata.items():
        metadata[key] = {
            field: _substitute(value, names) if isinstance(value, str) else value for field, value in fields.items()
        }
    (event,) = program["entry_events"]
    return {
        **program,
        "entry_events": [{**event, "arguments": ", ".join(arguments.values())}],
        "render_calls": [{**call, **metadata, "arguments": list(arguments), "signature": ", ".join(arguments)}],
    }


def _fuse_structured_hc_epilogues(module, projected):
    """Fold stream-ordered HC pairs after assigning the program identities.

    The selected implementation advertises epilogue support in TIR, so
    runtime verification can also reproduce artifacts emitted before fusion.
    """
    from collections import defaultdict
    from itertools import pairwise

    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer
    from flagmega.ir import verify_buffer_plan

    programs = {p["symbol"]: p for p in projected["programs"]}
    launches = projected["kernels"]
    indices = defaultdict(list)
    for index, launch in enumerate(launches):
        indices[launch["entry_symbol"]].append(index)
    if not any(
        c["family"] in ("hc_pre_down_gate", "hc_pre_collapse") for p in programs.values() for c in p["render_calls"]
    ):
        return projected

    buffers = verify_buffer_plan(module)
    removed = set()
    for function in projected["program_execution"]["functions"]:
        name = function["function"]
        frame = buffers.function_map[name]
        allocations = [a for a in buffers.physical_buffers if a.function == name]
        readers, definitions = _count_hc_storage_uses(Counter, programs, name, buffers, frame)

        gates = {}
        steps = function["steps"]
        for step_index, (first, second) in enumerate(pairwise(steps)):
            match = _match_hc_epilogue(
                first, second, removed, programs, indices, definitions, name, launches, _buffer, buffers, readers
            )
            if match is None:
                continue
            a, b, pa, pb, ca, cb, down_gate, tile, n, source_binding, result_binding, source, intermediate, outputs = (
                match
            )

            start = intermediate.mem_span.buffer.live_start
            elided = {intermediate.mem_span.buffer.id, *(v.mem_span.buffer.id for v in outputs)}
            geometry = {}
            int8 = ca.get("int8_weight_only") and ca.get("int8_chunk_k") and ca.get("int8_vector_load")
            if down_gate:
                if (
                    cb["rank"] != n
                    or any(_hc_overlaps(source, v) for v in outputs)
                    or not all(_hc_available_earlier(v, start, elided, allocations) for v in outputs)
                ):
                    continue
                metadata = {key: cb[key] for key in ("up_rank", "down_scale", "inject_in_scale", "inject_out_scale")}
                metadata["up_result"] = cb["result"]
                metadata["rank"] = cb["rank"]
                if "inject" in cb:
                    metadata["inject_result"] = cb["inject"]
                if int8 and ca["parameters"].get("int8_reuse_rows") and ca["k"] == 8192 and tile == 4:
                    metadata["k_unroll"] = 4
                    if module.metadata.get("dense_projection_encoding") == "Q6_K":
                        metadata["k_unroll"] = 2
                        geometry["maxnreg"] = 80
                    elif module.metadata.get("sm120_decode_tuning") == "seeded":
                        metadata["k_unroll"] = 2
                        geometry["maxnreg"] = 72
                    elif module.metadata.get("sm120_decode_tuning") is True:
                        metadata["k_unroll"] = 2
                        geometry["num_warps"] = 8
                    pa = {**pa, **geometry}
                elif int8 and ca["parameters"].get("int8_reuse_rows") and ca["k"] == 8192 and tile == 1:
                    metadata["k_unroll"] = 2
                programs[a] = _hc_epilogue_program(pa, ca, pb, cb, fused_down_gate=metadata)
                gates[b] = (a, source, intermediate, outputs)
            else:
                previous_gate = gates.get(steps[step_index - 1].get("symbol")) if step_index else None
                geometry = _fuse_hc_collapse(
                    match, int8, programs, buffers, readers, allocations, previous_gate,
                    launches[indices[a][0]]["task_owner_partition"], _buffer, _pointer,
                )
                if geometry is None:
                    continue
            for i, j in zip(indices[a], indices[b], strict=True):
                launches[i] = {**launches[i], **geometry, "calls": [*launches[i]["calls"], *launches[j]["calls"]]}
            programs[a]["calls"] = launches[indices[a][0]]["calls"]
            removed.add(b)

    return _finalize_hc_epilogue_rewrites(removed, projected, programs, launches)


def _fuse_hc_collapse(
    match, int8, programs, buffers, readers, allocations, previous_gate, owner_partition, _buffer, _pointer,
):
    a, _, pa, pb, ca, cb, _, tile, n, source_binding, result_binding, source, intermediate, outputs = match
    start = intermediate.mem_span.buffer.live_start
    elided = {intermediate.mem_span.buffer.id, *(v.mem_span.buffer.id for v in outputs)}
    count, width = cb["hc_count"], cb["width"]
    tile_c = max(1, tile // count)
    quantized = "q8_result" in cb
    if (ca["k"] != 256 or n != count * width or tile % count or width % tile_c
            or width == tile_c or quantized and (not int8 or width % 32)):
        return
    if quantized:
        tile_c = 32
    result, *packed = outputs
    norm = _hc_static_view(_buffer(cb, "inputs", "norm_x"), buffers.buffer_map)
    if norm is None or any(_hc_overlaps(norm, v) for v in outputs):
        return
    if any(_hc_overlaps(source, v) for v in packed):
        return
    if _hc_overlaps(source, result):
        # The immediately preceding gate may write a replacement
        # activation into the otherwise dead up projection slot.
        gate = previous_gate
        if gate is None:
            return
        down_symbol, down_norm, down, (up_act, *inject) = gate
        if (not _hc_same_value(source, up_act) or readers[source.mem_span.buffer.id] != 1
                or intermediate.mem_span.nbytes < up_act.mem_span.nbytes
                or result_binding["abi"]["alignment_bytes"] < source_binding["abi"]["alignment_bytes"]
                or any(_hc_overlaps(intermediate, v) for v in (down_norm, *inject, norm, *outputs))
                or not _hc_available_earlier(
                    intermediate, down.mem_span.buffer.live_start,
                    {intermediate.mem_span.buffer.id, down.mem_span.buffer.id}, allocations)):
            return
        elided.add(source.mem_span.buffer.id)
        down_program = programs[down_symbol]
        (down_call,) = down_program["render_calls"]
        pool = result_binding["runtime_argument"]
        if (
            pool not in down_call["arguments"]
            or pool not in ca["arguments"]
            or _hc_arguments(down_program, down_call)[pool] != _hc_arguments(pa, ca)[pool]
        ):
            return
        redirect = _pointer(result_binding)
    else:
        redirect = None
    if not all(_hc_available_earlier(v, start, elided, allocations) for v in outputs):
        return
    if redirect is not None:
        gate_fields = {**down_call["fused_down_gate"], "up_result": redirect}
        programs[down_symbol] = {
            **down_program,
            "render_calls": [{**down_call, "fused_down_gate": gate_fields}],
        }
        ca = {**ca, "value": redirect}
        if "value_row" in ca:
            ca["value_row"] = redirect
    tasks = width // tile_c
    geometry = {"grid": [tasks, 1, 1]}
    if quantized:
        geometry["num_warps"] = 8
    pa = {**pa, **geometry, "tasks_per_owner": tasks}
    collapse_fields = ("norm", "result", "width", "hc_count", "stream_scale")
    if quantized:
        collapse_fields += ("q8_result",)
    programs[a] = _hc_epilogue_program(
        pa, ca, pb, cb, fused_collapse={**{key: cb[key] for key in collapse_fields}, "tile_c": tile_c})
    geometry["task_owner_partition"] = {**owner_partition,
                                        "tasks_per_owner": tasks}
    return geometry


def _finalize_hc_epilogue_rewrites(removed, projected, programs, launches):
    if not removed:
        return projected
    for function in projected["program_execution"]["functions"]:
        function["steps"] = [
            step for step in function["steps"] if step["kind"] != "program" or step["symbol"] not in removed
        ]
    return {
        **projected,
        "programs": [p for symbol, p in programs.items() if symbol not in removed],
        "kernels": [launch for launch in launches if launch["entry_symbol"] not in removed],
    }


def _count_hc_storage_uses(counter_type, programs, name, buffers, frame):
    readers = counter_type()
    definitions = counter_type()
    seen = set()
    for program in programs.values():
        if program["owning_function"] != name:
            continue
        for call in program["render_calls"]:
            definitions[call["call"]] += 1
            if call["call"] in seen:
                continue
            seen.add(call["call"])
            for binding in _hc_buffers(call, "inputs"):
                if (view := buffers.buffer_map.get(binding["actual"])) is not None:
                    readers[view.mem_span.buffer.id] += 1
    for identity in (identity for _, identities in frame.outputs for identity in identities):
        readers[buffers.buffer_map[identity].mem_span.buffer.id] += 1
    for edge in frame.calls:
        for _, identity in edge.arguments:
            readers[buffers.buffer_map[identity].mem_span.buffer.id] += 1
    return readers, definitions


def _match_hc_epilogue(
    first, second, removed, programs, indices, definitions, name, launches, _buffer, buffers, readers
):
    a, b = first.get("symbol"), second.get("symbol")
    if (
        first["kind"] != "program"
        or second["kind"] != "program"
        or {a, b} & removed
        or a not in programs
        or b not in programs
        or not indices[a]
        or not indices[b]
        or len(indices[a]) != len(indices[b])
    ):
        return
    pa, pb = programs[a], programs[b]
    ca, cb = _hc_single_call(pa), _hc_single_call(pb)
    # A scoped function can instantiate one program with different
    # physical entry signatures. Replace a definition only when all
    # of its invocations share the same projected signature.
    if (
        ca is None
        or cb is None
        or ca["family"] != "block_fp8"
        or ca["variant"] != "simt"
        or definitions[ca["call"]] != 1
        or definitions[cb["call"]] != 1
        or not ca["parameters"].get("hc_epilogue_fusion")
        or ca["local_m"] != 1
        or cb.get("tokens") != 1
        or cb["family"] not in ("hc_pre_down_gate", "hc_pre_collapse")
        or pa["owning_function"] != name
        or pb["owning_function"] != name
        or pa["signature_arguments"] != pb["signature_arguments"]
    ):
        return
    if any(
        j != i + 1
        or launches[i]["call_path"] != launches[j]["call_path"]
        or launches[i]["argument_bindings"] != launches[j]["argument_bindings"]
        or any(
            launch["requires_grid_wide_sync"]
            or launch.get("stream_index", 0)
            or launch.get("invocation_kind") != "program"
            for launch in (launches[i], launches[j])
        )
        for i, j in zip(indices[a], indices[b], strict=True)
    ):
        return

    down_gate = cb["family"] == "hc_pre_down_gate"
    iq4 = ca.get("weight_encoding") == "IQ4_XS" and ca.get("iq4_schedule") == "fp32_simt"
    q5 = ca.get("weight_encoding") == "Q5_K" and ca.get("q5_k_dp4a_v4")
    ascend = ca.get("wide_schedule") == "proj" and ca.get("weight_encoding") in ("Q4_0", "Q8_0") and down_gate
    int8 = ca.get("int8_weight_only") and ca.get("int8_chunk_k") and ca.get("int8_vector_load")
    if not (int8 or iq4 or down_gate and q5 or ascend):
        return
    n = ca["local_n_capacity"]
    tile = n // pa.get("tasks_per_owner", 1) if int8 else (ca["tile_n"] if ascend else ca["dp4a_tile_n"])
    if ascend:
        # Each tile completes K before either gate is computed. The
        # head/gate boundary must be aligned, but the last tile may be masked.
        if ca.get("ascend_split_k_vocab") or cb["up_rank"] % tile or ca["active_n"] != str(n):
            return
    elif pa.get("tasks_per_owner", 1) <= 1 or pa["tasks_per_owner"] * tile != n:
        return
    source_binding = _buffer(ca, "inputs", "value")
    result_binding = _buffer(ca, "outputs", "result")
    intermediate_binding = _buffer(cb, "inputs", "down" if down_gate else "up")
    source, intermediate, use = (
        _hc_static_view(binding, buffers.buffer_map)
        for binding in (source_binding, result_binding, intermediate_binding)
    )
    outputs = [_hc_static_view(binding, buffers.buffer_map) for binding in _hc_buffers(cb, "outputs")]
    if (
        source is None
        or intermediate is None
        or use is None
        or any(v is None for v in outputs)
        or result_binding["abi"]["scalar_dtype"] != "float32"
        or not _hc_same_value(intermediate, use)
        or readers[intermediate.mem_span.buffer.id] != 1
        or intermediate.mem_span.buffer.live_start is None
    ):
        return
    return a, b, pa, pb, ca, cb, down_gate, tile, n, source_binding, result_binding, source, intermediate, outputs
