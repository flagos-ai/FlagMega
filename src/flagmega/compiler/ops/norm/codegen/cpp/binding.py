# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template section registrations for normalization operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_header_call

register_cpp_header_call(
    "norm/rms_norm",
    "portable",
    headers=("ftt/ops/norm/rms_norm.h",),
    body_lines=(
        "{{ entry.mesh_coordinates() }}",
        "{{ entry.thread_identity() }}",
        "    if (!({{ call.writer_active | cppexpr }})) return;",
        '{{ entry.parallel_loop("rms_outer_index", call.active_outer | default(call.outer_capacity)) }} {',
        "        ftt::ops::rms_norm_row(",
        "            {{ call.reduction_capacity }}, {{ call.normalization_size }},",
        "            {{ call.epsilon }}f, {{ call.weight_bias }}f,",
        "            [&](ftt::dim_t rms_reduction_offsets) -> bool {",
        "                (void)rms_reduction_offsets;",
        "                return ({{ call.active | cppexpr }});",
        "            },",
        "            [&](ftt::dim_t rms_reduction_offsets) -> float {",
        "                (void)rms_reduction_offsets;",
        "                return ftt::to_float({{ call.value }}[{{ call.value_offset | cppexpr }}]);",
        "            },",
        "            [&](ftt::dim_t rms_reduction_offsets) -> float {",
        "                (void)rms_reduction_offsets;",
        "                return ftt::to_float({{ call.weight }}[{{ call.weight_offset | cppexpr }}]);",
        "            },",
        "            [&](ftt::dim_t rms_reduction_offsets) {",
        "                (void)rms_reduction_offsets;",
        "                return {{ call.result }} + ({{ call.result_offset | cppexpr }});",
        "            });",
        "    }",
        "{{ entry.parallel_loop_end() }}",
    ),
)

register_cpp_template_sections(
    "shared/norm/norm_kernels",
    """
        norm_stats_worker_local kernels/norm/norm_stats/platforms/cpu_worker/portable
        norm_stats shared/norm/norm_stats
    """,
    header_suffixes={"norm_stats_worker_local": " platform=cpu_worker"},
)
