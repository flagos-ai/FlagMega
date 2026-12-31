# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project target and launch capabilities for built-in C++ templates."""

from collections.abc import Mapping

# The compatible stream ABI is also used by targets without cooperative launch.
_STREAM_LAUNCH = "entrypoints/platforms/nvidia/launch.cpp.jinja"
_HOST_LAUNCH_TEMPLATES = {
    "cpu": "entrypoints/platforms/cpu/_launch.cpp.jinja",
    "hexagon": "entrypoints/platforms/hexagon/launch.cpp.jinja",
}


def template_context(descriptor: Mapping[str, object]) -> dict[str, object]:
    platform = descriptor.get("platform")
    hexagon = platform == "hexagon"
    amd = platform == "amd"
    cpu = platform == "cpu"
    return {
        "host_launch_template": _HOST_LAUNCH_TEMPLATES.get(platform, _STREAM_LAUNCH),
        "cpp_grid_barrier_arg": platform in ("nvidia", "amd"),
        "cpp_workgroup_arena_declaration": descriptor.get("amd_lds_arena"),
        "cpp_use_warp_argmax": "amd_lds_arena" in descriptor,
        "cpp_fold_layer_calls": amd,
        "cpp_row_reduction_direct_local_store": amd,
        "cpp_reuse_grid_barrier_epoch": amd,
        "cpp_emulate_workgroups": cpu,
        "cpp_emit_execution_policy": cpu,
        "arch_runtime_header": "ftt/arch/hexagon/runtime.h" if hexagon else None,
        "cpp_extra_launch_decls": 'extern "C" __attribute__((weak)) int ftt_hexagon_launch_flags = 0;'
        if hexagon else None,
        "cpp_use_host_parallel_for": hexagon,
        "cpp_parallel_for_fn": "ftt::hexagon::parallel_for" if hexagon else None,
        "norm_ukernel_header": "ftt/arch/hexagon/ukernels_norm.h" if hexagon else None,
        "norm_vector_row_runner": "ftt::hexagon::norm_rows" if hexagon else None,
        "use_full_outer_capacity_loop": hexagon,
        "sme_batches_template": "kernels/_shared/_sme_batches.cpp.jinja",
        **descriptor,
    }


def annotate_quantized_dot(call: dict[str, object]) -> None:
    if (call["family"], call["variant"]) != ("quantized_matmul", "cpu_native"):
        return
    operation = {
        "fp16_hmx": "dot_fp16_hmx",
        "int16_block32": "dot_int16_block32",
    }.get(call.get("mode"))
    call["uses_prequantized_block_dot"] = operation is not None
    call["quantized_dot_op"] = operation or "dot"
