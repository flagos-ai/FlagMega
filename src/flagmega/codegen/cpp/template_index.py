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
        text.append(f'{{% include "{self.body}" %}}')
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
            body, family, variant, platform, parameters, guarded,
        )
    return result


TEMPLATE_ALIASES = {
    **_variants(
        "matmul/dense_matmul/platforms/cpu",
        "kernels/matmul/dense_matmul/platforms/cpu/packed_k_major_gemv.cpp.jinja",
        "packed_k_major_gemv_norm_stats", variant_option="packed_variant",
    ),
    **_variants(
        "matmul/dense_matmul/platforms/cpu_worker",
        "kernels/matmul/dense_matmul/platforms/cpu_worker/packed_k_major_gemv.cpp.jinja",
        "packed_k_major_gemv_norm_stats", variant_option="packed_variant",
    ),
    **_variants(
        "sampling/greedy_sample/platforms/cpu_worker",
        "kernels/sampling/greedy_sample/distributed_argmax.cpp.jinja",
        "distributed_argmax", options=(("sampling_worker", "true"),),
    ),
    **_variants(
        "attention/gather_reduce_qkv_rope_with_cache", "shared/attention/qkv_rope_with_cache.cpp.jinja",
        "decode",
        options=(('qkv_rope_family', '"gather_reduce_qkv_rope_with_cache"'),),
    ),
    **_variants(
        "attention/gather_reduce_qkv_rope_with_cache/platforms/cpu_worker",
        "shared/attention/qkv_rope_with_cache.cpp.jinja",
        "decode",
        options=(('qkv_rope_family', '"gather_reduce_qkv_rope_with_cache"'), ('qkv_rope_worker', 'true')),
    ),
    **_variants(
        "attention/paged_attention_combine", "shared/attention/paged_attention_combine.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/paged_attention_combine/platforms/cpu_worker",
        "shared/attention/paged_attention_combine.cpp.jinja",
        "decode",
        options=(('attention_combine_worker', 'true'),),
    ),
    **_variants(
        "attention/paged_attention_combine/platforms/hexagon",
        "shared/attention/paged_attention_combine.cpp.jinja",
        "decode", options=(("attention_combine_hexagon", "true"),),
    ),
    **_variants(
        "attention/paged_attention_gated_combine", "shared/attention/paged_attention_combine.cpp.jinja",
        "decode",
        options=(('attention_combine_family', '"paged_attention_gated_combine"'),),
    ),
    **_variants(
        "attention/paged_attention_gated_combine/platforms/cpu_worker",
        "shared/attention/paged_attention_combine.cpp.jinja",
        "decode",
        options=(('attention_combine_worker', 'true'), ('attention_combine_family', '"paged_attention_gated_combine"')),
    ),
    **_variants(
        "attention/paged_attention_partial", "shared/attention/paged_attention_partial.cpp.jinja",
        "decode decode_t128 decode_t16 decode_t256 decode_t32",
        variant_option="paged_attention_partial_variant",
    ),
    **_variants(
        "attention/paged_attention_partial/platforms/cpu_worker",
        "shared/attention/paged_attention_partial.cpp.jinja",
        "decode_t16 decode_t64",
        variant_option="paged_attention_partial_variant",
        options=(('paged_attention_partial_worker', 'true'),),
    ),
    **_variants(
        "attention/paged_attention_partial/platforms/hexagon",
        "shared/attention/platforms/hexagon/paged_attention_partial.cpp.jinja",
        "decode decode_t128 decode_t16 decode_t256 decode_t32",
        variant_option="paged_attention_partial_variant",
    ),
    **_variants(
        "attention/qkv_rope_with_cache", "shared/attention/qkv_rope_with_cache.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/qkv_rope_with_cache/platforms/cpu_worker", "shared/attention/qkv_rope_with_cache.cpp.jinja",
        "decode",
        options=(('qkv_rope_worker', 'true'),),
    ),
    **_variants(
        "attention/qkv_rope_with_cache/platforms/hexagon",
        "shared/attention/platforms/hexagon/qkv_rope_with_cache.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/rotary_embedding", "shared/attention/rotary_embedding.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/rotary_embedding/platforms/hexagon",
        "shared/attention/platforms/hexagon/rotary_embedding.cpp.jinja",
        "decode",
    ),
    **_variants(
        "attention/update_paged_attention_kv_cache", "shared/attention/update_paged_attention_kv_cache.cpp.jinja",
        "decode",
        guarded=False,
    ),
    **_variants(
        "attention/update_paged_attention_kv_cache/platforms/cpu_worker",
        "shared/attention/update_paged_attention_kv_cache.cpp.jinja", "decode",
        options=(("worker", "true"),), guarded=False,
    ),
    **_variants(
        "attention/update_paged_attention_kv_cache_pair",
        "shared/attention/update_paged_attention_kv_cache.cpp.jinja",
        "decode",
        guarded=False,
    ),
    **_variants(
        "distributed/distributed_boxing", "shared/distributed/distributed_boxing.cpp.jinja",
        "gather_reduce_scatter tensor_load tensor_store",
        variant_option="distributed_boxing_variant",
    ),
    **_variants(
        "distributed/distributed_boxing/platforms/cpu_worker", "shared/distributed/distributed_boxing.cpp.jinja",
        "tensor_load tensor_store",
        variant_option="distributed_boxing_variant",
        options=(('distributed_boxing_worker', 'true'),),
    ),
    **_variants(
        "elementwise/elementwise", "shared/elementwise/elementwise.cpp.jinja",
        "add cast div mul ple_gate_arm scale sigmoid signed_root_sigmoid silu",
        variant_option="elementwise_variant",
    ),
    **_variants(
        "elementwise/elementwise", "shared/elementwise/elementwise.cpp.jinja",
        "elu",
        variant_option="elementwise_variant",
        guarded=False,
    ),
    **_variants(
        "elementwise/elementwise/platforms/hexagon", "shared/elementwise/elementwise.cpp.jinja",
        "add cast div mul scale sigmoid signed_root_sigmoid silu",
        variant_option="elementwise_variant", options=(("hexagon", "true"),),
    ),
    **_variants(
        "elementwise/reduce_sum", "shared/elementwise/reduce_sum.cpp.jinja",
        "local tiled_rows",
        variant_option="reduce_sum_variant",
    ),
    **_variants(
        "embedding/embedding", "shared/embedding/embedding.cpp.jinja",
        "decode",
    ),
    **_variants(
        "embedding/embedding/platforms/hexagon", "shared/embedding/platforms/hexagon/embedding.cpp.jinja",
        "decode",
    ),
    **_variants(
        "matmul/dense_matmul", "shared/matmul/dense_matmul.cpp.jinja",
        "gemv packed_k_major_gemv split_k_n_packed_k_major_gemv split_k_packed_k_major_gemv",
        variant_option="dense_matmul_variant",
    ),
    **_variants(
        "matmul/dense_matmul/platforms/cpu_worker", "shared/matmul/dense_matmul.cpp.jinja",
        "gemv",
        variant_option="dense_matmul_variant",
        options=(('dense_worker', 'true'),),
    ),
    **_variants(
        "matmul/dense_matmul_glu", "shared/matmul/dense_matmul_glu.cpp.jinja",
        "gemv packed_k_major_gemv",
        variant_option="dense_matmul_glu_variant",
    ),
    **_variants(
        "norm/norm_apply", "shared/norm/norm_apply.cpp.jinja",
        "local",
    ),
    **_variants(
        "norm/norm_apply/platforms/hexagon", "shared/norm/norm_apply.cpp.jinja",
        "local", options=(("hexagon", "true"),),
    ),
    **_variants(
        "norm/norm_apply/platforms/cpu_worker", "shared/norm/norm_apply.cpp.jinja",
        "local", options=(("worker", "true"),), guarded=False,
    ),
    **_variants(
        "norm/norm_stats", "shared/norm/norm_stats.cpp.jinja",
        "local",
    ),
    **_variants(
        "norm/norm_stats/platforms/hexagon", "shared/norm/norm_stats.cpp.jinja",
        "local", options=(("hexagon", "true"),),
    ),
    **_variants(
        "tensor/broadcast_to/platforms/cpu_worker", "kernels/tensor/broadcast_to/local.cpp.jinja",
        "local",
        options=(('broadcast_worker', 'true'),),
        guarded=False,
    ),
    **_variants(
        "tensor/pad/platforms/cpu_worker", "shared/tensor/tensor_transform.cpp.jinja",
        "local",
        options=(("transform_family", '"pad"'), ("transform_worker", "true")),
    ),
    **_variants(
        "tensor/pad", "shared/tensor/tensor_transform.cpp.jinja",
        "local",
        options=(('transform_family', '"pad"'),),
    ),
    **_variants(
        "tensor/slice/platforms/cpu_worker", "shared/tensor/tensor_transform.cpp.jinja",
        "local",
        options=(("transform_family", '"slice"'), ("transform_worker", "true")),
    ),
    **_variants(
        "tensor/slice", "shared/tensor/tensor_transform.cpp.jinja",
        "local",
        options=(('transform_family', '"slice"'),),
    ),
    **_variants(
        "elementwise/elementwise/platforms/cpu_worker", "shared/elementwise/elementwise.cpp.jinja",
        "add mul ple_gate_arm sigmoid silu",
        variant_option="elementwise_variant",
        options=(("worker", "true"),),
        guarded=False,
    ),
    **_variants(
        "attention/rope/platforms/cpu_worker", "kernels/attention/rope/decode.cpp.jinja",
        "decode", options=(("worker", "true"),), guarded=False,
    ),
    **_variants(
        "attention/rotary_embedding/platforms/cpu_worker", "shared/attention/rotary_embedding.cpp.jinja",
        "decode", options=(("worker", "true"),),
    ),
    **_variants(
        "residual/hc_gate_scale/platforms/cpu_worker", "kernels/residual/hc_gate_scale/local.cpp.jinja",
        "local", options=(("worker", "true"),), guarded=False,
    ),
    **_variants(
        "elementwise/reduce_sum/platforms/cpu_worker", "shared/elementwise/reduce_sum.cpp.jinja",
        "local", variant_option="reduce_sum_variant",
        options=(("worker", "true"),),
    ),
    **_variants(
        "sampling/greedy_sample/platforms/hexagon", "kernels/sampling/greedy_sample/distributed_argmax.cpp.jinja",
        "distributed_argmax", options=(("hexagon", "true"),), guarded=False,
    ),

    **_variants(
        "recurrent/gdn_convolution/platforms/hexagon", "shared/recurrent/causal_conv1d.cpp.jinja",
        "persistent", options=(("convolution_family", '"gdn_convolution"'), ("hexagon", "true")),
    ),
    **{
        path: alias
        for family in ("gdn_convolution", "ple_convolution")
        for platform, options in (("", ()), ("/platforms/cpu_worker", (("worker", "true"),)))
        for path, alias in _variants(
            f"recurrent/{family}{platform}", "shared/recurrent/causal_conv1d.cpp.jinja", "persistent",
            options=(("convolution_family", f'"{family}"'), *options),
        ).items()
    },
    **_variants(
        "matmul/dense_matmul_glu/platforms/cpu", "shared/matmul/dense_matmul_glu_packed.cpp.jinja",
        "packed_k_major_gemv", guarded=False,
    ),
    **_variants(
        "matmul/dense_matmul_glu/platforms/cpu_worker", "shared/matmul/dense_matmul_glu_packed.cpp.jinja",
        "packed_k_major_gemv", options=(("worker", "true"),), guarded=False,
    ),
    **_variants(
        "matmul/qkv_parallel_linear/platforms/cpu", "shared/matmul/qkv_parallel_linear_packed.cpp.jinja",
        "packed_fused_gemv", guarded=False,
    ),
    **_variants(
        "matmul/qkv_parallel_linear/platforms/cpu_worker", "shared/matmul/qkv_parallel_linear_packed.cpp.jinja",
        "packed_fused_gemv", options=(("worker", "true"),), guarded=False,
    ),
}
