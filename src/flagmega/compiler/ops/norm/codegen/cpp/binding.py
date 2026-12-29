# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template section registrations for normalization operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections

register_cpp_template_sections(
    "shared/norm/norm_kernels",
    """
        norm_stats_worker_local kernels/norm/norm_stats/platforms/cpu_worker/portable
        norm_stats shared/norm/norm_stats
    """,
    header_suffixes={"norm_stats_worker_local": " platform=cpu_worker"},
)
