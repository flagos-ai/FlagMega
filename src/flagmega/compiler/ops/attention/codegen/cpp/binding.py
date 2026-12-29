# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases and section registrations for attention operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants

register_cpp_template_variants(
    "attention/rotary_embedding",
    "shared/attention/rotary_embedding.cpp.jinja",
    "decode",
)
register_cpp_template_variants(
    "attention/rotary_embedding/platforms/hexagon",
    "shared/attention/platforms/hexagon/rotary_embedding.cpp.jinja",
    "decode",
)
register_cpp_template_variants(
    "attention/rotary_embedding/platforms/cpu_worker",
    "shared/attention/rotary_embedding.cpp.jinja",
    "decode",
    options=(("worker", "true"),),
)
register_cpp_template_variants(
    "attention/update_paged_attention_kv_cache",
    "shared/attention/update_paged_attention_kv_cache.cpp.jinja",
    "decode",
    guarded=False,
)
register_cpp_template_variants(
    "attention/update_paged_attention_kv_cache/platforms/cpu_worker",
    "shared/attention/update_paged_attention_kv_cache.cpp.jinja",
    "decode",
    options=(("worker", "true"),),
    guarded=False,
)

register_cpp_template_sections(
    "shared/attention/attention_epilogues",
    """
        gated_attention kernels/attention/paged_attention_gated_combine/platforms/amd/gated_attention
    """,
    header_suffixes={"gated_attention": " platform=amd"},
)
register_cpp_template_sections(
    "kernels/attention/rope/platforms/hexagon/decode",
    """
        qsa_indexer_amd_decode kernels/attention/qsa_indexer/platforms/amd/decode
        rope_decode kernels/attention/rope/decode
    """,
)
register_cpp_template_sections(
    "kernels/attention/update_paged_attention_kv_cache/platforms/hexagon/decode",
    """
        dsa_paged_attention_amd_decode kernels/attention/dsa_paged_attention/platforms/amd/decode
        append_value_cache_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_append_value_cache
        bind_rotary_inputs_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_bind_rotary_inputs
        rotate_query_key_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_rotate_query_key
    """,
)
register_cpp_template_sections(
    "shared/attention/platforms/hexagon/qkv_rope_with_cache",
    """
        rotate_decode_rows_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_rotate_decode_rows
    """,
)
