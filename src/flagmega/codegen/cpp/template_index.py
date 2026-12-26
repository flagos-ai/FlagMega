# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Variant names that dispatch into a shared C++ template body."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemplateAlias:
    body: str
    family: str
    variant: str
    platform: str
    options: tuple[tuple[str, str], ...]
    guarded: bool

    def source(self) -> str:
        text = [f"// flagmega-kernel: {self.family}/{self.variant} platform={self.platform}"]
        text.extend(f"{{% set {name} = {value} %}}" for name, value in self.options)
        if self.guarded:
            text.append("{% if render_calls is defined %}")
        text.append(f'{{% set alias_body = "{self.body}" %}}')
        text.append('{% include "entrypoints/kernel_body.cpp.jinja" %}')
        if self.guarded:
            text.append("{% endif %}")
        return "\n".join((*text, ""))


def _variants(directory: str, body: str, names: str, *, variant_option: str = "",
              options: tuple[tuple[str, str], ...] = (), guarded: bool = True) -> dict[str, TemplateAlias]:
    parts = directory.split("/")
    family = parts[1]
    platform = parts[3] if len(parts) > 3 else "generic"
    result = {}
    for variant in names.split():
        parameters = (*options, (variant_option, f'"{variant}"')) if variant_option else options
        result[f"kernels/{directory}/{variant}.cpp.jinja"] = TemplateAlias(
            f"kernels/{body}", family, variant, platform, parameters, guarded,
        )
    return result


TEMPLATE_ALIASES = {
    **_variants(
        "attention/gather_reduce_qkv_rope_with_cache", "attention/qkv_rope_with_cache/_function.cpp.jinja",
        "decode",
        options=(('qkv_rope_family', '"gather_reduce_qkv_rope_with_cache"'),),
    ),
    **_variants(
        "attention/gather_reduce_qkv_rope_with_cache/platforms/cpu_worker",
        "attention/qkv_rope_with_cache/_function.cpp.jinja",
        "decode",
        options=(('qkv_rope_family', '"gather_reduce_qkv_rope_with_cache"'), ('qkv_rope_worker', 'true')),
    ),
    **_variants(
        "attention/paged_attention_combine", "attention/paged_attention_combine/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/paged_attention_combine/platforms/cpu_worker",
        "attention/paged_attention_combine/_function.cpp.jinja",
        "decode",
        options=(('attention_combine_worker', 'true'),),
    ),
    **_variants(
        "attention/paged_attention_combine/platforms/hexagon",
        "attention/paged_attention_combine/platforms/hexagon/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/paged_attention_gated_combine", "attention/paged_attention_combine/_function.cpp.jinja",
        "decode",
        options=(('attention_combine_family', '"paged_attention_gated_combine"'),),
    ),
    **_variants(
        "attention/paged_attention_gated_combine/platforms/cpu_worker",
        "attention/paged_attention_combine/_function.cpp.jinja",
        "decode",
        options=(('attention_combine_worker', 'true'), ('attention_combine_family', '"paged_attention_gated_combine"')),
    ),
    **_variants(
        "attention/paged_attention_partial", "attention/paged_attention_partial/_function.cpp.jinja",
        "decode decode_t128 decode_t16 decode_t256 decode_t32",
        variant_option="paged_attention_partial_variant",
    ),
    **_variants(
        "attention/paged_attention_partial/platforms/cpu_worker",
        "attention/paged_attention_partial/_function.cpp.jinja",
        "decode_t16 decode_t64",
        variant_option="paged_attention_partial_variant",
        options=(('paged_attention_partial_worker', 'true'),),
    ),
    **_variants(
        "attention/paged_attention_partial/platforms/hexagon",
        "attention/paged_attention_partial/platforms/hexagon/_function.cpp.jinja",
        "decode decode_t128 decode_t16 decode_t256 decode_t32",
        variant_option="paged_attention_partial_variant",
    ),
    **_variants(
        "attention/qkv_rope_with_cache", "attention/qkv_rope_with_cache/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/qkv_rope_with_cache/platforms/cpu_worker", "attention/qkv_rope_with_cache/_function.cpp.jinja",
        "decode",
        options=(('qkv_rope_worker', 'true'),),
    ),
    **_variants(
        "attention/qkv_rope_with_cache/platforms/hexagon",
        "attention/qkv_rope_with_cache/platforms/hexagon/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/rotary_embedding", "attention/rotary_embedding/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/rotary_embedding/platforms/hexagon",
        "attention/rotary_embedding/platforms/hexagon/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/update_paged_attention_kv_cache", "attention/update_paged_attention_kv_cache/_function.cpp.jinja",
        "decode",
        guarded=False,
    ),
    **_variants(
        "attention/update_paged_attention_kv_cache_pair",
        "attention/update_paged_attention_kv_cache/_function.cpp.jinja",
        "decode",
        guarded=False,
    ),
    **_variants(
        "distributed/distributed_boxing", "distributed/distributed_boxing/_function.cpp.jinja",
        "gather_reduce_scatter tensor_load tensor_store",
        variant_option="distributed_boxing_variant",
    ),
    **_variants(
        "distributed/distributed_boxing/platforms/cpu_worker", "distributed/distributed_boxing/_function.cpp.jinja",
        "tensor_load tensor_store",
        variant_option="distributed_boxing_variant",
        options=(('distributed_boxing_worker', 'true'),),
    ),
    **_variants(
        "elementwise/elementwise", "elementwise/elementwise/_function.cpp.jinja",
        "add cast div mul ple_gate_arm scale sigmoid signed_root_sigmoid silu",
        variant_option="elementwise_variant",
    ),
    **_variants(
        "elementwise/elementwise", "elementwise/elementwise/_function.cpp.jinja",
        "elu",
        variant_option="elementwise_variant",
        guarded=False,
    ),
    **_variants(
        "elementwise/elementwise/platforms/hexagon", "elementwise/elementwise/platforms/hexagon/_function.cpp.jinja",
        "add cast div mul scale sigmoid signed_root_sigmoid silu",
        variant_option="elementwise_variant",
    ),
    **_variants(
        "elementwise/reduce_sum", "elementwise/reduce_sum/_function.cpp.jinja",
        "local tiled_rows",
        variant_option="reduce_sum_variant",
    ),
    **_variants(
        "embedding/embedding", "embedding/embedding/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "embedding/embedding/platforms/hexagon", "embedding/embedding/platforms/hexagon/_function.cpp.jinja",
        "decode",
    ),
    **_variants(
        "matmul/dense_matmul", "matmul/dense_matmul/_function.cpp.jinja",
        "gemv packed_k_major_gemv split_k_n_packed_k_major_gemv split_k_packed_k_major_gemv",
        variant_option="dense_matmul_variant",
    ),
    **_variants(
        "matmul/dense_matmul/platforms/cpu_worker", "matmul/dense_matmul/_function.cpp.jinja",
        "gemv",
        variant_option="dense_matmul_variant",
        options=(('dense_worker', 'true'),),
    ),
    **_variants(
        "matmul/dense_matmul_glu", "matmul/dense_matmul_glu/_function.cpp.jinja",
        "gemv packed_k_major_gemv",
        variant_option="dense_matmul_glu_variant",
    ),
    **_variants(
        "norm/norm_apply", "norm/norm_apply/_function.cpp.jinja",
        "local",
    ),
    **_variants(
        "norm/norm_apply/platforms/hexagon", "norm/norm_apply/platforms/hexagon/_function.cpp.jinja",
        "local",
    ),
    **_variants(
        "norm/norm_stats", "norm/norm_stats/_function.cpp.jinja",
        "local",
    ),
    **_variants(
        "norm/norm_stats/platforms/hexagon", "norm/norm_stats/platforms/hexagon/_function.cpp.jinja",
        "local",
    ),
    **_variants(
        "tensor/broadcast_to/platforms/cpu_worker", "tensor/broadcast_to/local.cpp.jinja",
        "local",
        options=(('broadcast_worker', 'true'),),
        guarded=False,
    ),
    **_variants(
        "tensor/pad/platforms/cpu_worker", "tensor/tensor_transform/_function.cpp.jinja",
        "local",
        options=(("transform_family", '"pad"'), ("transform_worker", "true")),
    ),
    **_variants(
        "tensor/pad", "tensor/tensor_transform/_function.cpp.jinja",
        "local",
        options=(('transform_family', '"pad"'),),
    ),
    **_variants(
        "tensor/slice/platforms/cpu_worker", "tensor/tensor_transform/_function.cpp.jinja",
        "local",
        options=(("transform_family", '"slice"'), ("transform_worker", "true")),
    ),
    **_variants(
        "tensor/slice", "tensor/tensor_transform/_function.cpp.jinja",
        "local",
        options=(('transform_family', '"slice"'),),
    ),
}
