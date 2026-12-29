# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases and section registrations for tensor operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants

register_cpp_template_variants(
    "tensor/repack",
    "shared/tensor/tensor_transform.cpp.jinja",
    "portable",
    options=(("transform_family", '"repack"'),),
)
register_cpp_template_variants(
    "tensor/broadcast_to/platforms/cpu_worker",
    "kernels/tensor/broadcast_to/portable.cpp.jinja",
    "portable",
    options=(("broadcast_worker", "true"),),
    guarded=False,
)
register_cpp_template_variants(
    "tensor/pad/platforms/cpu_worker",
    "shared/tensor/tensor_transform.cpp.jinja",
    "portable",
    options=(("transform_family", '"pad"'), ("transform_worker", "true")),
)
register_cpp_template_variants(
    "tensor/pad",
    "shared/tensor/tensor_transform.cpp.jinja",
    "portable",
    options=(("transform_family", '"pad"'),),
)
register_cpp_template_variants(
    "tensor/slice/platforms/cpu_worker",
    "shared/tensor/tensor_transform.cpp.jinja",
    "portable",
    options=(("transform_family", '"slice"'), ("transform_worker", "true")),
)
register_cpp_template_variants(
    "tensor/slice",
    "shared/tensor/tensor_transform.cpp.jinja",
    "portable",
    options=(("transform_family", '"slice"'),),
)
register_cpp_template_sections(
    "kernels/tensor/broadcast_to/platforms/hexagon/portable",
    """
        broadcast_to_local kernels/tensor/broadcast_to/portable
    """,
)
register_cpp_template_sections(
    "kernels/tensor/concat/portable",
    """
        tensor_transform shared/tensor/tensor_transform
    """,
)
