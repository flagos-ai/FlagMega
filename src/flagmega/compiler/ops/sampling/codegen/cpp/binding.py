# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases and section registrations for sampling operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants

register_cpp_template_variants(
    "sampling/greedy_sample/platforms/cpu_worker",
    "kernels/sampling/greedy_sample/distributed_argmax.cpp.jinja",
    "distributed_argmax",
    options=(("sampling_worker", "true"),),
)
register_cpp_template_variants(
    "sampling/greedy_sample/platforms/hexagon",
    "kernels/sampling/greedy_sample/distributed_argmax.cpp.jinja",
    "distributed_argmax",
    options=(("argmax_ukernel_header", '"ftt/arch/hexagon/ukernels_hvx.h"'),),
    guarded=False,
)
register_cpp_template_sections(
    "kernels/sampling/greedy_sample/distributed_argmax",
    """
        embedding shared/embedding/embedding
    """,
)
