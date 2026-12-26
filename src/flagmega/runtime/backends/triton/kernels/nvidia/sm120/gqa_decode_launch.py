# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gqa decode launch."""


import triton

from flagmega.contracts.attention_launch import (
    MultiRowDecodeConfig,
    multirow_config,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gqa_decode import DEFAULT_CONFIG


def launch_decode_layer(
    q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
    table, out, layer_id, *, round_intermediates=True, advance_sequence=False,
    config=DEFAULT_CONFIG, q_workspace=None, query_start_loc=None,
):
    """Enqueue one layer on the active stream with the paged cache ABI.

    The cache is contiguous [page, layer, K/V, token, KV head, dimension].
    Q, gate, and output are contiguous [1, 24, 256]; current K/V are
    [1, 4, 256]. All activation storage uses the same dtype. The two-launch
    variant requires a Q-shaped workspace on the same device.
    """
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gqa_decode import (
        flagmega_main_gqa_advance_seq,
        flagmega_main_gqa_decode_attn_fused,
        flagmega_main_gqa_paged_attn_gated,
        flagmega_main_gqa_qk_norm_rope_kv_cache,
    )

    shape = (cache.shape[0], cache.shape[1])
    _, query_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    geometry = (query_heads, kv_heads, head_dim, cosine.shape[-1], cache.shape[3], head_dim ** -0.5)
    options = {
        "BLOCK_N": config.block_n,
        "NUM_WARPS": config.num_warps,
        "NUM_STAGES": config.num_stages,
        "ISSUE_V_WITH_K": config.issue_v_with_k,
        "CLAMPED_TILES": config.clamped_tiles,
        "ROUND_INTERMEDIATES": round_intermediates,
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "maxnreg": config.maxnreg,
    }
    if config.variant == "1launch":
        dimensions = dict(
            zip(
                ("NUM_Q_HEADS", "NUM_KV_HEADS", "HEAD_DIM", "ROTARY_DIM", "BLOCK_SIZE", "SCALE"), geometry, strict=False
            )
        )
        kernels = (flagmega_main_gqa_decode_attn_fused[(query_heads,)](
            q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens,
            slot_mapping, table, out, layer_id, *shape, query_start_loc=query_start_loc, **dimensions, **options,
        ),)
    elif config.variant == "2launch" and q_workspace is not None:
        dimensions = dict(
            zip(
                ("NUM_Q_HEADS", "NUM_KV_HEADS", "HEAD_DIM", "ROTARY_DIM", "BLOCK_SIZE", "SCALE"), geometry, strict=False
            )
        )
        prep = flagmega_main_gqa_qk_norm_rope_kv_cache[(query_heads + kv_heads,)](
            q, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
            table, q_workspace, layer_id, *shape, round_intermediates, num_warps=1, **dimensions,
        )
        attn = flagmega_main_gqa_paged_attn_gated[(query_heads,)](
            q_workspace, gate, cache, seq_lens, table, out, layer_id, *shape, **dimensions, **options,
        )
        kernels = (prep, attn)
    else:
        raise ValueError("expected 1launch or 2launch with a Q workspace")
    if advance_sequence:
        kernels += (flagmega_main_gqa_advance_seq[(1,)](seq_lens, num_warps=1),)
    return kernels


def launch_decode_layer_m(
    q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
    table, out, layer_id, *, round_intermediates=True, advance_sequence=False,
    config: MultiRowDecodeConfig | None = None, query_start_loc=None,
):
    """Enqueue one multi-row layer using the same paged-cache ABI as decode-1."""
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gqa_decode import (
        flagmega_main_gqa_advance_seq,
        flagmega_main_gqa_decode_attn_fused_m,
    )

    rows, query_heads, head_dim = q.shape
    kv_heads, block_size = k.shape[1], cache.shape[3]
    if rows < 2:
        raise ValueError("multi-row GQA requires at least two rows")
    if config is None:
        config = multirow_config(rows, query_heads, kv_heads, head_dim, block_size)
    grid = (query_heads // config.heads_per_cta, triton.cdiv(rows, config.rows_per_cta))
    kernel = flagmega_main_gqa_decode_attn_fused_m[grid](
        q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping, table, out,
        layer_id, *cache.shape[:2], rows, config.heads_per_cta, config.rows_per_cta, config.num_warps,
        config.kv_unroll, config.num_stages, config.issue_v_with_k, config.q_in_bf16,
        config.clamped_tiles, round_intermediates, query_start_loc,
        query_heads, kv_heads, head_dim, cosine.shape[-1], block_size, head_dim ** -0.5,
        num_warps=config.num_warps, num_stages=config.num_stages, maxnreg=config.maxnreg,
    )
    if advance_sequence:
        return kernel, flagmega_main_gqa_advance_seq[(1,)](seq_lens, rows, num_warps=1)
    return (kernel,)
