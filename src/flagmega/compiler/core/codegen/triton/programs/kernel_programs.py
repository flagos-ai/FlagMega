# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel programs."""

import ast
import hashlib
import io
import re
import tokenize
from collections.abc import Mapping

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.contracts import (
    vector_core_program_options as ascend_program_options,
)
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
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError
from flagmega.ir.formats.block_formats import Q5_V4_SPLIT_GEOMETRIES as Q5_V4_SPLIT_GEOMETRIES
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


def _project_inline_f16_arguments(projected):
    """Bind only the typed buffer views that each Split-K phase accesses."""
    views = {}
    for program in projected["programs"]:
        for call in program["render_calls"]:
            plan = call.get("ascend_split_k_vocab", {})
            if plan.get("prepare", True):
                continue
            if call["ascend_vocab_phase"] == "gemv":
                names = ["_fm_value", "_fm_weight", "_fm_partials"]
                operands = plan["gemv_bindings"]
            else:
                names = ["_fm_partials", "_fm_result"]
                operands = plan["reduce_bindings"]
            arguments = program["signature_arguments"]
            views[program["symbol"]] = [(arguments.index(root), dtype, offset) for root, dtype, offset in operands]
            signature = ", ".join(names)
            (event,) = program["entry_events"]
            program.update(
                signature_arguments=names,
                typed_signature_arguments=names,
                signature=signature,
                scalar_arguments=[],
                scoped_entry_arguments=[],
                render_calls=[{**call, "arguments": names, "signature": signature}],
                entry_events=[{**event, "arguments": signature}],
            )
    for launch in projected["kernels"]:
        if launch["entry_symbol"] not in views:
            continue
        bindings = []
        dynamic = []
        for index, dtype, offset in views[launch["entry_symbol"]]:
            base = launch["argument_bindings"][index]
            if base["kind"] not in {"argument", "pointer"} or base.get("scope_stride_bytes", 0):
                raise CodegenError("Inline Split-K Ascend GEMV requires an unscoped pointer binding.")
            if index in launch["dynamic_argument_indices"]:
                dynamic.append(len(bindings))
            bindings.append(
                dict(
                    kind="pointer",
                    source=base["source"],
                    dtype=dtype,
                    byte_offset=base.get("byte_offset", 0) + offset,
                    scope_stride_bytes=0,
                )
            )
        launch.update(argument_bindings=bindings, dynamic_argument_indices=dynamic)
    return projected


_UNICODE_IDENT_RE = re.compile(r"[^\W\d]\w*")


def _collect_identifiers(value, out: set[str]) -> None:
    if isinstance(value, str):
        try:
            tree = ast.parse(value, mode="eval")
        except SyntaxError:
            try:
                out.update(
                    tok.string
                    for tok in tokenize.generate_tokens(io.StringIO(value).readline)
                    if tok.type == tokenize.NAME
                )
            except (tokenize.TokenError, IndentationError):
                out.update(_UNICODE_IDENT_RE.findall(value))
        else:
            out.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
    elif isinstance(value, Mapping):
        for item in value.values():
            _collect_identifiers(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_identifiers(item, out)


def _prune_ascend_program(program) -> list[int] | None:
    if (
        program.get("entry_alias")
        or program.get("pipeline_schedule")
        or program.get("device_functions")
        or program.get("device_context_abi")
        or any("cold_stage_phase" in call for call in program.get("render_calls", ()))
    ):
        return None
    sig_args = list(program.get("signature_arguments", ()))
    if len(sig_args) <= 1:
        return None
    used: set[str] = set(program.get("scalar_arguments", ()))
    _collect_identifiers(program.get("entry_events", ()), used)
    _collect_identifiers(program.get("init_norm_sum_sq"), used)
    _collect_identifiers(program.get("ragged_state_advance"), used)
    keep = [i for i, name in enumerate(sig_args) if name in used]
    if not keep or len(keep) == len(sig_args):
        return None
    typed_args = list(program.get("typed_signature_arguments", sig_args))
    kept_names = [sig_args[i] for i in keep]
    kept_typed = [typed_args[i] for i in keep]
    kept_set = set(kept_names)
    program.update(
        signature_arguments=kept_names,
        typed_signature_arguments=kept_typed,
        signature=",\n    ".join(kept_typed),
        scalar_arguments=[n for n in program.get("scalar_arguments", ()) if n in kept_set],
        scoped_entry_arguments=[a for a in program.get("scoped_entry_arguments", ()) if a["name"] in kept_set],
    )
    if "unspecialized_pointer_arguments" in program:
        program["unspecialized_pointer_arguments"] = [
            n for n in program["unspecialized_pointer_arguments"] if n in kept_set
        ]
    return keep


def _prune_unused_ascend_arguments(projected):
    """Drop unused enclosing-function parameters from Ascend kernel entrypoints."""
    pruned = {
        program["symbol"]: keep
        for program in projected["programs"]
        if (keep := _prune_ascend_program(program)) is not None
    }
    if not pruned:
        return projected
    for launch in projected["kernels"]:
        keep = pruned.get(launch.get("entry_symbol"))
        if keep is None:
            continue
        old_bindings = launch["argument_bindings"]
        old_dynamic = set(launch.get("dynamic_argument_indices", ()))
        launch["argument_bindings"] = [old_bindings[i] for i in keep]
        launch["dynamic_argument_indices"] = [ni for ni, oi in enumerate(keep) if oi in old_dynamic]
    return projected


def describe_kernel_programs(module, plan, descriptor):
    """Bind complete entries or project cuts without changing buffer ownership."""
    from flagmega.compiler.core.codegen.triton.programs.projection.structured_epilogues import (
        _fuse_structured_hc_epilogues,
    )

    raw = plan.get("programs")
    if module.metadata.get("kernel_program_execution") is not None:
        from .structured_programs import describe_structured_programs, enable_bounded_pdl

        projected = describe_structured_programs(module, plan, descriptor)
        projected = _fuse_structured_hc_epilogues(module, projected)
        if module.metadata.get("sm120_ordinary_decode"):
            _reuse_screened_candidates(projected["programs"], projected["kernels"])
        if module.metadata.get("sm120_nvfp4_overlap_gather"):
            projected = _overlap_nvfp4_gather(module, projected, descriptor["runtime_binding"])
        _overlap_compact_bank_stage(projected)
        if module.metadata.get("compact_shared_expert_overlap"):
            from flagmega.abi.programs.shared_expert import shared_expert_launch_options

            launches = projected["kernels"]
            for index, options in shared_expert_launch_options(module, launches, descriptor["runtime_binding"]).items():
                launches[index].update(options)
        if descriptor.get("platform") == "ascend":
            return _prune_unused_ascend_arguments(_project_inline_f16_arguments(projected))
        if module.metadata.get("nvidia_pdl") or _can_enable_static_pdl(module, descriptor, projected):
            enable_bounded_pdl(projected)
        from .structured.pdl import attach_device_ragged_state_advance, attach_pdl_norm_sum_sq

        attach_device_ragged_state_advance(module, descriptor, projected)
        attach_pdl_norm_sum_sq(module, descriptor, projected)
        return projected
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
    projected = _describe_program_partition(module, raw, descriptor)
    for program, launch in zip(projected["programs"], projected["kernels"], strict=True):
        launch.update(ascend_program_options(descriptor.get("platform"), program["render_calls"]))
    return projected


def _can_enable_static_pdl(module, descriptor, projected):
    if module.metadata.get("prefer_static_pdl") is not True:
        return False
    from flagmega.abi.programs.contracts import is_static_pdl_eligible, is_static_pdl_schedule

    return (
        is_static_pdl_eligible(
            module.metadata, module.metadata.get("target_capability", {}), descriptor["runtime_binding"],
        )
        and is_static_pdl_schedule(projected["kernels"])
    )


def _overlap_compact_bank_stage(projected):
    """Overlap small-T bank_stage_async PCIe copies on stream 1 with shared + resident MoE compute."""
    launches = projected["kernels"]
    by_entry = {p["symbol"]: p for p in projected["programs"]}

    def _single_call(launch):
        prog = by_entry.get(launch.get("entry_symbol"))
        if prog is None or len(prog.get("render_calls", ())) != 1:
            return None
        return prog["render_calls"][0]

    for i, launch in enumerate(launches):
        call = _single_call(launch)
        if (
            call is None
            or call.get("family") != "bank_stage_async"
            or not call.get("stage_all_tokens")
            or call.get("skip_stage")
            or launch.get("requires_grid_wide_sync")
            or launch.get("stream_index", 0) != 0
        ):
            continue
        path = launch.get("call_path")
        for j in range(i + 1, len(launches)):
            nxt = launches[j]
            if nxt.get("call_path") != path or nxt.get("requires_grid_wide_sync") or nxt.get("stream_index", 0) != 0:
                break
            ncall = _single_call(nxt)
            if ncall is not None and ncall.get("family") in ("bank_resolve", "bank_stage_async"):
                break
            if (
                ncall is not None
                and ncall.get("family") == "routed_nvfp4_mlp"
                and ncall.get("variant") == "sm120_compact_m8"
                and ncall.get("native_phase") == "cold_gate_up"
            ):
                launches[i] = {**launch, "stream_index": 1, "fork_gather": True}
                launches[j] = {**nxt, "join_gather": True}
                break


def _overlap_nvfp4_gather(module, projected, runtime_binding):
    """Fork between route selection and the first routed projection."""
    from flagmega.abi.programs.dependencies import verify_program_dependencies

    launches = projected["kernels"]
    by_entry = {program["symbol"]: program for program in projected["programs"]}
    starts = [i for i, launch in enumerate(launches) if launch.get("expert_cache_phase") == "plan"]
    split_hits = module.metadata.get("sm120_nvfp4_overlap_hits") is True
    gates = [i for i, launch in enumerate(launches) if launch.get("expert_projection_phase") != "miss" and any(
        call["family"] == "routed_experts_nvfp4_gate_up"
        for call in by_entry[launch["entry_symbol"]]["render_calls"])]
    if not starts or len(starts) != len(gates):
        raise CodegenError("Overlapped NVFP4 gather requires one cache plan and routed gate per layer.")
    proof = []
    prior_layer = []
    for start, gate in zip(starts, gates, strict=True):
        plan, copy = launches[start:start + 2]
        shared = launches[start + 2:gate]
        plan_call, = by_entry[plan["entry_symbol"]]["render_calls"]
        layer = plan_call["constexprs"]["LAYER"]
        shared_gate = f"layer_{layer}_shared_gate_up"
        if (copy.get("expert_cache_phase") != "copy" or not shared
                or any(launch["requires_grid_wide_sync"] or launch["call_path"]
                       or launch.get("invocation_kind") != "program" for launch in (plan, copy, *shared))
                or not any(call in (shared_gate, f"{shared_gate}.packed")
                           for launch in shared for call in launch["calls"])):
            raise CodegenError("NVFP4 gather and the shared expert must form adjacent ordinary branches.")
        proof.extend((
            {"symbol": plan["symbol"], "calls": plan["calls"], "depends_on": prior_layer},
            {"symbol": copy["symbol"], "calls": copy["calls"], "depends_on": [plan["symbol"]]},
        ))
        previous = [plan["symbol"]] if split_hits else prior_layer
        for launch in shared:
            proof.append({"symbol": launch["symbol"], "calls": launch["calls"], "depends_on": previous})
            previous = [launch["symbol"]]
        prior_layer = [copy["symbol"], *previous]
        if split_hits:
            gate_hit, gate_miss, down_hit, down_miss = launches[gate:gate + 4]
            phases = (gate_hit, gate_miss, down_hit, down_miss)
            calls = [by_entry[p["entry_symbol"]]["render_calls"][0] for p in phases]
            _, layers, offsets, ids, stage = plan_call["pointers"]
            if (tuple(p.get("expert_projection_phase") for p in phases) != ("hit", "miss", "hit", "miss")
                    or any(p["call_path"] or p["requires_grid_wide_sync"] for p in phases)
                    or any(c["constexprs"]["LAYER"] != layer for c in calls)
                    or any(c["pointers"][1:5] != [stage, layers, offsets, ids] for c in calls)
                    or any(c["family"] != "routed_experts_nvfp4_down" for c in calls[2:])):
                details = [(p["entry_symbol"], p.get("expert_projection_phase"), c["family"])
                           for p, c in zip(phases, calls, strict=True)]
                raise CodegenError(
                    f"NVFP4 cache overlap requires adjacent gate and down phases for layer {layer}. "
                    f"Found {details}."
                )
            # The copy only touches missed routes' Stage slices or cache slots.
            # The planner excludes all selected experts' slots from eviction.
            # Hit kernels read resident slots only, and gate/down writes are
            # indexed by route. A miss can read fetched weights after the join.
            launches[start + 1] = {**copy, "stream_index": 1, "fork_gather": True}
            launches[gate:gate + 4] = [gate_hit, down_hit, {**gate_miss, "join_gather": True}, down_miss]
        else:
            launches[start] = {**plan, "stream_index": 1, "fork_gather": True}
            launches[start + 1] = {**copy, "stream_index": 1}
            launches[gate] = {**launches[gate], "join_gather": True}
    _, completion = verify_program_dependencies(module, proof, runtime_binding, with_device_completion=True)
    if any(completion.values()):
        raise CodegenError("Overlapped NVFP4 gather cannot cross a device completion boundary.")
    if split_hits and (module.metadata.get("nvfp4_dynamic_slots") == 0 or "nvfp4_cache_victims" in module.metadata):
        _fuse_expert_plans(projected, by_entry, starts)
    return projected


def _fuse_expert_plans(projected, programs, starts):
    """Pass the selected IDs directly from the routing warp to the cache planner."""
    from flagmega.compiler.core.codegen.triton.programs.projection.structured_epilogues import (
        _hc_epilogue_program,
        _hc_single_call,
    )

    launches = projected["kernels"]
    removed = set()
    for start in starts:
        route, plan = launches[start - 1:start + 1]
        route_program, plan_program = (programs[k["entry_symbol"]] for k in (route, plan))
        call = _hc_single_call(route_program)
        cache, = plan_program["render_calls"]
        constants = cache["constexprs"]
        _, _, offsets, ids, _ = cache["pointers"]
        if (call is None or call["family"] != "staged_routing" or call["variant"] != "warp"
                or call["rows"] != 1 or call["k"] != constants["TOP_K"]
                or call["capacity"] != constants["NUM_EXPERTS"] or call["indices_pointer"] != ids
                or route["grid"] != [1, 1, 1] or route["requires_grid_wide_sync"]
                or route["call_path"] or route.get("stream_index", 0) or route.get("invocation_kind") != "program"
                or route["argument_bindings"] != plan["argument_bindings"]
                or route_program["signature_arguments"] != plan_program["signature_arguments"]):
            continue
        fused = _hc_epilogue_program(route_program, call, plan_program, cache, expert_cache_plan={
            "offsets": offsets, "layer": constants["LAYER"], "layers": constants["NUM_LAYERS"],
            "slot_bytes": constants["STAGE_SLOT_BYTES"], "slot_tile": constants["SLOT_TILE"],
            "ranked": constants.get("RANKED_VICTIMS", False),
        })
        combined_calls = [*route["calls"], *plan["calls"]]
        route_program.update(fused, calls=combined_calls)
        launches[start - 1] = {**route, "calls": combined_calls, "expert_cache_phase": "plan"}
        removed.add(plan["entry_symbol"])
    projected["programs"] = [p for p in projected["programs"] if p["symbol"] not in removed]
    projected["kernels"] = [k for k in launches if k["entry_symbol"] not in removed]


def verify_q8_schedule_export(manifest, module, records):
    """Re-derive the schedule and exact Q8 sources from the final typed IR."""
    from flagmega.compiler.core.codegen.triton.renderer import RENDERER_VERSION
    from flagmega.compiler.core.codegen.triton.tir_package import (
        describe_tir_package,
        prepare_tir_package,
        render_tir_package,
    )

    codegen = manifest["codegen"]
    schedule = plain_package_value(module.metadata.get("q8_schedule"))
    if (
        schedule is None
        or schedule != manifest.get("metadata", {}).get("q8_schedule")
        or schedule != codegen.get("q8_schedule")
        or codegen.get("renderer") != RENDERER_VERSION
    ):
        raise ArtifactError("Artifact Q8_0 schedule does not match its final IR or renderer.")
    try:
        descriptor = describe_tir_package(module, specialize_readonly_layout=True)
    except (CodegenError, IRVerificationError) as error:
        raise ArtifactError(f"Cannot rederive the exported Q8_0 schedule. {error}") from error
    if descriptor.get("q8_schedule") != schedule or plain_package_value(descriptor.get("kernels")) != codegen.get(
        "kernels"
    ):
        raise ArtifactError("Artifact Q8_0 launch geometry differs from its final IR.")
    launches = {}
    for launch in descriptor["kernels"]:
        launches.setdefault(launch.get("entry_symbol", launch["symbol"]), []).append(launch)
    sources = {record["symbol"]: record for record in records}
    programs = [
        program
        for program in descriptor["programs"]
        if any(
            call.get("weight_encoding") == "Q8_0" and call["family"] == "block_fp8" for call in program["render_calls"]
        )
    ]
    prepared = prepare_tir_package({**descriptor, "programs": programs}, RENDERER_VERSION)
    for program in prepared["programs"]:
        symbol = program["symbol"]
        invocations = launches[symbol]
        context = {**prepared, "programs": (program,), "kernels": invocations, "source_invocations": tuple(invocations)}
        source = render_tir_package(context, RENDERER_VERSION).encode("utf-8")
        record = sources.get(symbol)
        if record is not None and hashlib.sha256(source).hexdigest() == record["source_sha256"]:
            continue
        message = f"Artifact Q8_0 source differs from the resolved schedule for {symbol}."
        raise ArtifactError(message)


def _same_program_contract(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, Mapping)
            and actual.keys() == expected.keys()
            and all(_same_program_contract(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_same_program_contract(left, right) for left, right in zip(actual, expected, strict=True))
        )
    return type(actual) is type(expected) and actual == expected


def verified_option_programs(codegen, kernels, module):
    """Reload options by rebuilding the authoritative typed package, losslessly."""
    from flagmega.abi.programs.contracts import verify_source_program_literals
    from flagmega.compiler.core.codegen.triton.tir_package import describe_tir_package

    expected = describe_tir_package(module)
    raw = codegen.get("kernels")
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != len(kernels)
        or expected.get("kernel_program_schema") != codegen.get("kernel_program_schema")
        or not _same_program_contract(raw, plain_package_value(expected.get("kernels")))
    ):
        raise ArtifactError("Program options/resources differ from the rebuilt typed package.")
    verify_source_program_literals(codegen, raw, kernels)
    return tuple(
        {**spec, "grid": tuple(spec["grid"]), "dynamic_argument_indices": tuple(spec["dynamic_argument_indices"])}
        for spec in raw
    )


from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    IQ4_V2_ROW_GEOMETRIES as IQ4_V2_ROW_GEOMETRIES,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    IQ4_V2_SPLIT_K_GEOMETRIES as IQ4_V2_SPLIT_K_GEOMETRIES,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    _entry_item_id as _entry_item_id,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    _incoming_completion as _incoming_completion,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    greedy_sample_chunk as greedy_sample_chunk,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    greedy_sample_phase_geometry as greedy_sample_phase_geometry,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    greedy_sample_strided_workers as greedy_sample_strided_workers,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import (
    iq4_v2_geometry_supported as iq4_v2_geometry_supported,
)
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_program_partition import (
    _describe_program_partition as _describe_program_partition,
)
from flagmega.compiler.core.codegen.triton.programs.projection.program_phases import (
    _reuse_screened_candidates as _reuse_screened_candidates,
)
from flagmega.compiler.core.codegen.triton.programs.projection.program_phases import (
    _tile_decode_elementwise as _tile_decode_elementwise,
)
