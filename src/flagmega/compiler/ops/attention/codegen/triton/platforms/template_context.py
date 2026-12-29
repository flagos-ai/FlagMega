# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Platform-specific Triton template context hooks for attention operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.templates import register_triton_template_context_hook


def _nvidia_attention_template_context(_context):
    return {
        "bounded_trig_template": "kernels/attention/rotary_embedding/platforms/nvidia/bounded_trig.py.jinja",
        "pack_int8_template": "kernels/attention/update_paged_attention_kv_cache/platforms/nvidia/pack_int8.py.jinja",
    }


register_triton_template_context_hook("nvidia", _nvidia_attention_template_context)
