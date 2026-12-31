# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases for recurrent operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants

register_cpp_template_variants(
    "recurrent/gdn_convolution/platforms/hexagon",
    "kernels/recurrent/gdn_convolution/platforms/hexagon/portable.cpp.jinja",
    "persistent",
    options=(
        ("convolution_family", '"gdn_convolution"'),
        ("convolution_vector_template", '"kernels/recurrent/gdn_convolution/platforms/hexagon/portable.cpp.jinja"'),
        ("convolution_vector_headers", '("ftt/ops/recurrent/recurrent_rows.h", "ftt/arch/hexagon/host_api.h")'),
    ),
)
for _platform, _options in (("", ()), ("/platforms/cpu_worker", (("worker", "true"),))):
    register_cpp_template_variants(
        f"recurrent/gdn_convolution{_platform}",
        "shared/recurrent/causal_conv1d.cpp.jinja",
        "persistent",
        options=(("convolution_family", '"gdn_convolution"'), *_options),
    )
