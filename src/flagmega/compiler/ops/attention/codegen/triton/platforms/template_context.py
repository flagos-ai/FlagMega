# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Platform-specific Triton template context hooks for attention operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.templates import register_triton_template_context_hook


def _nvidia_attention_template_context(_context):
    return {
        "attention_bounded_sincos_module": (
            "flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.bounded_trig"
        ),
        "attention_pack_int8_module": (
            "flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.pack_int8"
        ),
    }


register_triton_template_context_hook("nvidia", _nvidia_attention_template_context)
