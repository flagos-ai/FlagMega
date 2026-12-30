# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Platform-specific Triton template context hooks for embedding operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.templates import register_triton_template_context_hook

register_triton_template_context_hook(
    "ascend",
    lambda _ctx: {"embedding_small_block_encodings": ("Q4_0", "Q8_0"), "embedding_row_tasks": True},
)
register_triton_template_context_hook(
    "nvidia",
    lambda ctx: (
        {
            "embedding_iq4_dequant_module": (
                "flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.nvidia.dequant"
            ),
            "embedding_export_iq4_codebook": True,
        }
        if ctx.get("target_architecture") == "sm120"
        else {}
    ),
)
register_triton_template_context_hook(
    "amd",
    lambda _ctx: {
        "embedding_kernel_header_suffix": " platform=amd",
        "embedding_iq4_dequant_module": (
            "flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.amd.dequant"
        ),
    },
)
