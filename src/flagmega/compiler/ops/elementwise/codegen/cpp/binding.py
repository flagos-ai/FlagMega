# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases and section registrations for elementwise operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants

register_cpp_template_variants(
    "elementwise/elementwise",
    "shared/elementwise/elementwise.cpp.jinja",
    "add cast div mul scale sigmoid signed_root_sigmoid silu",
    variant_option="elementwise_variant",
)
register_cpp_template_variants(
    "elementwise/elementwise",
    "shared/elementwise/elementwise.cpp.jinja",
    "elu",
    variant_option="elementwise_variant",
    guarded=False,
)
register_cpp_template_variants(
    "elementwise/elementwise/platforms/hexagon",
    "shared/elementwise/elementwise.cpp.jinja",
    "add cast div mul scale sigmoid signed_root_sigmoid silu",
    variant_option="elementwise_variant",
    options=(
        ("elementwise_ukernel_header", '"ftt/arch/hexagon/ukernels_elementwise.h"'),
        (
            "elementwise_vector_template",
            '"kernels/elementwise/elementwise/platforms/hexagon/apply_vectors.cpp.jinja"',
        ),
        ("use_full_capacity_loop", "true"),
        ("emit_cpu_attention_diagnostic", "false"),
    ),
)
register_cpp_template_variants(
    "elementwise/elementwise/platforms/cpu_worker",
    "shared/elementwise/elementwise.cpp.jinja",
    "add mul signed_root_sigmoid sigmoid silu",
    variant_option="elementwise_variant",
    options=(("worker", "true"),),
    guarded=False,
)
register_cpp_template_variants(
    "elementwise/reduce_sum",
    "shared/elementwise/reduce_sum.cpp.jinja",
    "portable tiled_rows",
    variant_option="reduce_sum_variant",
)
register_cpp_template_variants(
    "elementwise/reduce_sum/platforms/cpu_worker",
    "shared/elementwise/reduce_sum.cpp.jinja",
    "portable",
    variant_option="reduce_sum_variant",
    options=(("worker", "true"),),
)
register_cpp_template_sections(
    "shared/elementwise/row_reductions",
    """
        reduce_sum shared/elementwise/reduce_sum
    """,
)
register_cpp_template_sections(
    "kernels/elementwise/reduce_sum/platforms/hexagon/portable",
    """
        qkv_rope_with_cache_rotate_heads kernels/attention/qkv_rope_with_cache/_rotate_heads
        update_paged_attention_kv_cache shared/attention/update_paged_attention_kv_cache
    """,
)
