# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton device functions for NVIDIA SM120."""


from flagmega.contracts.attention_launch import MultiRowDecodeConfig as MultiRowDecodeConfig

# Keep these defaults in sync with the codegen launch configuration.
MULTIROW_CONFIGS = {
    2: MultiRowDecodeConfig(2, 1, 4, 4),
    3: MultiRowDecodeConfig(2, 1, 4, 4),
    4: MultiRowDecodeConfig(3, 1, 4, 4),
    5: MultiRowDecodeConfig(2, 1, 4, 4, issue_v_with_k=True),
    6: MultiRowDecodeConfig(2, 1, 4, 4, q_in_bf16=False, clamped_tiles=True),
}


def multirow_config(rows, query_heads, kv_heads, head_dim, block_size):
    if (query_heads, kv_heads, head_dim, block_size) == (24, 4, 256, 256) and rows in MULTIROW_CONFIGS:
        return MULTIROW_CONFIGS[rows]
    group_size = query_heads // kv_heads
    heads = next(divisor for divisor in (3, 2, 1) if group_size % divisor == 0)
    return MultiRowDecodeConfig(heads, 1, 4, 4)


DEFAULT_DECODE_PARAMETERS = {
    "block_n": 16,
    "num_warps": 4,
    "num_stages": 1,
    "issue_v_with_k": False,
    "maxnreg": None,
    "clamped_tiles": False,
}
