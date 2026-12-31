# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases and section registrations for embedding operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants

register_cpp_template_variants(
    "embedding/embedding",
    "shared/embedding/embedding.cpp.jinja",
    "decode",
)
register_cpp_template_variants(
    "embedding/embedding/platforms/hexagon",
    "shared/embedding/platforms/hexagon/embedding.cpp.jinja",
    "decode",
)
register_cpp_template_sections(
    "kernels/embedding/embedding/platforms/cpu_worker/decode",
    """
        embedding_hexagon shared/embedding/platforms/hexagon/embedding
        routed_bank_gate_up_amd_amd_dp4a_q4_0x8 kernels/moe/routed_bank_gate_up/platforms/amd/amd_dp4a_q4_0x8
    """,
)
