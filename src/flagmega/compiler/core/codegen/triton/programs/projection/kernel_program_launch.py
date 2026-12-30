# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel program launch."""


from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.package.package_plan import plain_package_value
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
from flagmega.compiler.core.codegen.triton.programs.synchronization import (
    verify_corex_local_barriers,
)
from flagmega.errors import CodegenError
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


def _build_program_launch(
    streams,
    device_completion,
    symbol,
    segment,
    device_channels,
    visited_events,
    warps,
    selected,
    request,
    task_owner,
    descriptor,
    grid,
    external_writes,
    module,
    contiguous_gdn,
    corex_local,
    corex_single_cta,
):

    completes_device = streams is not None and device_completion[symbol]
    if completes_device:
        segment.append({"kind": "barrier", "scope": "device", "reason": "program_device_completion"})
    device_channels[symbol] = completes_device or any(
        e["kind"] == "barrier"
        and e.get("scope") == "device"
        or e.get("barrier_before")
        and e.get("barrier_scope") == "device"
        for e in visited_events
    )
    if any(warps < int(c.get("parameters", {}).get("compute_num_warps", 1)) for c in selected.values()):
        raise CodegenError("Kernel program warp count is below a selected callee requirement.")
    synchronized = any(
        (e["kind"] == "barrier" and e.get("scope") in {"grid", "device"})
        or (e.get("barrier_before") and e.get("barrier_scope") in {"grid", "device"})
        for e in visited_events
    )
    internal_grid_sync = [
        c for c in selected.values()
        if int(c.get("facts", {}).get("internal_grid_barriers", 0)) > 0
        # Boxing orders peer reads through the emitted barriers and program dependencies.
        or (c.get("family") != "distributed_boxing" and "grid_sync" in c.get("facts", {}).get("requires", ()))
    ]
    if corex_single_cta:
        verify_corex_local_barriers(internal_grid_sync)
    else:
        synchronized |= bool(internal_grid_sync)
    synchronized |= completes_device
    if corex_local and synchronized:
        raise CodegenError("CoreX ordinary launches cannot contain grid or device waits.")
    if (
        "launch_recipe" in request or task_owner and any(c["family"] == "block_fp8" for c in selected.values())
    ) and synchronized:
        raise CodegenError("Independent dynamic tiles cannot contain grid/device waits.")
    if request.get("launch_pdl") and synchronized:
        raise CodegenError("PDL programs cannot require grid-wide synchronization.")
    if "requires_grid_wide_sync" in request and request["requires_grid_wide_sync"] != bool(synchronized):
        raise CodegenError("Program requires_grid_wide_sync differs from its internal barriers.")
    if descriptor.get("platform") == "ascend" and synchronized:
        raise CodegenError("Ascend Triton programs cannot request a grid or device barrier.")
    launch = {
        "symbol": symbol,
        "grid": grid,
        "num_warps": warps,
        "dynamic_argument_indices": list(descriptor["dynamic_argument_indices"]),
        "requires_grid_wide_sync": bool(synchronized),
        "calls": list(request["calls"]),
        **(
            {key: plain_package_value(request[key]) for key in ("execution_mesh", "program_kind", "data_placement")}
            if "execution_mesh" in request
            else {}
        ),
        **({"launch_recipe": plain_package_value(request["launch_recipe"])} if "launch_recipe" in request else {}),
        **({"launch_pdl": request["launch_pdl"]} if "launch_pdl" in request else {}),
        **({"maxnreg": request["maxnreg"]} if "maxnreg" in request else {}),
        **({"enable_static_shared": request["enable_static_shared"]} if "enable_static_shared" in request else {}),
        **({"task_owner_partition": task_owner} if task_owner else {}),
        **(
            {
                "depends_on": list(request["depends_on"]),
                "stream_index": streams[symbol],
                "external_writes": list(external_writes[symbol]),
                "device_completion": bool(completes_device),
            }
            if streams is not None
            else {}
        ),
    }
    if task_owner and task_owner.get("persistent_ascend"):
        # The partition retains the complete logical tile count for verification.
        cores = module.metadata["target_capability"]["vector_core_num"]
        launch["grid"] = [min(cores, task_owner["tasks_per_owner"]), 1, 1]
    if synchronized and any("routed_grid" in c for c in selected.values()):
        raise CodegenError("Routed expert launches publish through program completion.")
    if contiguous_gdn:
        launch["compile_options"] = {"num_stages": contiguous_gdn["num_stages"]}
    stages = {
        call["parameters"]["num_stages"] for call in selected.values()
        if call.get("facts", {}).get("independent_prefill") and "num_stages" in call["parameters"]
    }
    if stages:
        (stage_count,) = stages
        launch["compile_options"] = {"num_stages": stage_count}
    target = descriptor.get("target") or getattr(module, "metadata", {}).get("target")
    node_map = getattr(module, "node_map", {})
    cluster_sizes = {
        int(size)
        for call_id, call in selected.items()
        if (size := getattr(node_map.get(call_id), "metadata", {}).get(
            "kernel_cluster_size",
            call.get("parameters", {}).get("cluster_size"),
        )) is not None and int(size) != 1
    }
    if len(cluster_sizes) > 1:
        raise CodegenError(f"Kernel program calls disagree on cluster_size: {sorted(cluster_sizes)}.")
    if cluster_sizes:
        (cluster_size,) = cluster_sizes
        launch["compile_options"] = {**launch.get("compile_options", {}), "num_ctas": cluster_size}
    if any(
        selected.get(call, {}).get("parameters", {}).get("enable_fp_fusion") is False
        for call in request["calls"]
    ):
        launch["compile_options"] = {**launch.get("compile_options", {}), "enable_fp_fusion": False}
    if any(
        getattr(node_map.get(call), "metadata", {}).get("lowered_from") == "nn.gated_delta_net"
        and (
            bool(task_owner)
            or (
                target == "nvidia-sm90"
                and selected.get(call, {}).get("facts", {}).get("phased_whole_head") is True
            )
        )
        for call in request["calls"]
    ):
        launch["compile_options"] = {**launch.get("compile_options", {}), "enable_fp_fusion": False}
    return launch



def _emit_program_definition(
    selected,
    used_functions,
    attention_head_mesh,
    descriptor,
    module,
    task_owner,
    contiguous_gdn,
    mesh_context,
    programs,
    symbol,
    warps,
    segment,
    request,
    pipeline,
    completion_elisions,
):
    inline_function = None
    if any(c.get("facts", {}).get("warp_specialized_entry") for c in selected.values()) and used_functions:
        # Native warp specialization must be lowered in the kernel entry,
        # including through an ordinary distributed ABI wrapper.
        if len(used_functions) != 1:
            raise CodegenError("Warp-specialized entries require one direct inline function boundary.")
        inline_function = next(iter(used_functions))
    templates = {}
    whole_head_cta = any(call.get("whole_head_cta") for call in selected.values())
    if attention_head_mesh or descriptor.get("platform") == "ascend":
        families = {(call["family"], call["variant"]) for call in selected.values()}
        templates["kernel_templates"] = tuple(
            template
            for spec, template in zip(
                descriptor["kernel_template_specs"], descriptor["kernel_templates"], strict=True
            )
            if (spec["kernel"], spec["variant"]) in families
        )
        if attention_head_mesh and module.metadata.get("paged_attention_kv_lookahead") is True:
            templates["paged_attention_kv_lookahead"] = True
    if task_owner and (
        whole_head_cta
        or any(call["family"] in ("fp32_router_logits", "greedy_sample") for call in selected.values())
    ):
        (callee,) = selected.values()
        # These standalone entries use a family-specific task count.
        # Dense GEMV templates interpret it as an output tile schedule.
        (template,) = (
            template
            for spec, template in zip(
                descriptor["kernel_template_specs"], descriptor["kernel_templates"], strict=True
            )
            if (spec["kernel"], spec["variant"]) == (callee["family"], callee["variant"])
        )
        templates["kernel_templates"] = (template,)
    if contiguous_gdn:
        templates["shared_silu"] = True
    if whole_head_cta:
        mesh_context["single_owner_cta_tasks"] = True
        if not any(call.get("phased_whole_head") for call in selected.values()):
            templates.update(gdn_helper_variant="persistent", shared_silu=True)
    programs.append(
        {
            "symbol": symbol,
            "num_warps": warps,
            "entry_events": segment,
            **(
                {
                    key: request[key]
                    for key in (
                        "grid",
                        "maxnreg",
                        "enable_static_shared",
                        "launch_pdl",
                        "requires_grid_wide_sync",
                        "depends_on",
                        "program_kind",
                    )
                    if key in request
                }
            ),
            "render_calls": list(selected.values()),
            "device_functions": list(used_functions.values()),
            "pipeline_schedule": pipeline,
            **({"tasks_per_owner": task_owner["tasks_per_owner"]} if task_owner else {}),
            **({"attention_head_mesh": True} if attention_head_mesh else {}),
            "completed_device_barriers": completion_elisions,
            **({"mesh_context": mesh_context} if mesh_context else {}),
            **({"entry_inline_function": inline_function} if inline_function else {}),
            **templates,
        }
    )
