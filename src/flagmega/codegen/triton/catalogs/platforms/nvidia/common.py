# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared NVIDIA Triton decode catalog."""

from dataclasses import replace
from functools import lru_cache

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model


def _ordinary_decode_implementations():
    from flagmega.codegen.triton.catalogs.matmul.split_n_gemv import split_n_lowp_gemv_implementations
    from flagmega.codegen.triton.implementation import TritonImplementation

    return (
        *split_n_lowp_gemv_implementations(),
        TritonImplementation("tir.greedy_sample.local_argmax", "greedy_sample", "distributed_argmax",
                            {"vocab_tile": 1024, "single_owner": True},
                            {"tie_break": "lowest_index", "single_owner": True}),
        TritonImplementation("tir.dense_matmul.warp_gemv", "dense_matmul", "warp_gemv",
                            {"tile_n": 4, "compute_num_warps": 4},
                            facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"}),
        TritonImplementation("tir.update_paged_attention_kv_cache.decode_local",
                            "update_paged_attention_kv_cache", "decode_local", {"elements_per_program": 128},
                            {"single_owner_ordinary": True}, facts={"internal_grid_barriers": 0}),
    )


@lru_cache(maxsize=1)
def _ordinary_portable_model():
    base = portable_triton_implementation_model()
    preferences = {
        **base.preferences,
        "greedy_sample": (*base.preferences.get("greedy_sample", ()), "tir.greedy_sample.local_argmax"),
    }
    return replace(base, implementations=(*base.implementations, *_ordinary_decode_implementations()),
                   preferences=preferences, use_cost_model=True)
