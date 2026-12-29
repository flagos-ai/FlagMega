# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases and section registrations for distributed operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants

register_cpp_template_variants(
    "distributed/distributed_boxing",
    "shared/distributed/distributed_boxing.cpp.jinja",
    "gather_reduce_scatter tensor_load tensor_store",
    variant_option="distributed_boxing_variant",
)
register_cpp_template_variants(
    "distributed/distributed_boxing/platforms/cpu_worker",
    "shared/distributed/distributed_boxing.cpp.jinja",
    "tensor_load tensor_store",
    variant_option="distributed_boxing_variant",
    options=(("distributed_boxing_worker", "true"),),
)
register_cpp_template_sections(
    "shared/distributed/boxing_kernels",
    """
        distributed_boxing shared/distributed/distributed_boxing
    """,
)
