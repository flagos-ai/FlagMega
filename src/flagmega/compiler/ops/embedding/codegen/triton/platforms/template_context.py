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
        {"embedding_codebook_template": "kernels/_shared/ggml/platforms/nvidia/iq4_codebook.py.jinja"}
        if ctx.get("target_architecture") == "sm120"
        else {}
    ),
)
register_triton_template_context_hook(
    "amd",
    lambda _ctx: {
        "embedding_kernel_header_suffix": " platform=amd",
        "embedding_native_helpers_template": "kernels/_shared/ggml/platforms/amd/native_gguf.py.jinja",
        "embedding_iq4_lookup_expr": "_flagmega_amd_signed_byte(_flagmega_amd_iq4_nl_lookup(code.to(tl.uint32)), 0)",
    },
)
