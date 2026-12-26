# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon launch capabilities derived from verified kernel selections."""

from collections.abc import Sequence
from typing import TypedDict

from flagmega.errors import CodegenError

# Kernels of a Hexagon program that keep a prefill call's rows independent of
# each other (padded rows cannot reach a prompt row), and the stateful ones
# whose Hexagon templates honor valid_rows (state advanced by the prompt rows only,
# padded rows kept finite). A program claims valid-rows/v1 only when every
# kernel is one of these: any other stateful kernel would advance by all rows.
_ROW_LOCAL_FAMILIES = frozenset({
    "block_fp8", "broadcast_to", "dense_matmul", "elementwise", "embedding", "greedy_sample", "interleaved_projection",
    "matmul_glu", "norm_apply", "norm_stats", "pad", "paged_attention_combine", "paged_attention_partial", "reduce_sum",
    "rotary_embedding", "routed_experts", "slice", "tensor_transform",
})
_VALID_ROWS_KERNELS = frozenset({
    ("qkv_rope_with_cache", "decode"), ("gdn_convolution", "persistent"), ("gdn_recurrent", "persistent"),
})


class _KernelSelection(TypedDict):
    family: str
    variant: str


class HexagonCall(_KernelSelection, total=False):
    weight_encoding: str
    symbol: str


def launch_flags(calls: Sequence[HexagonCall]) -> list[str]:
    """Return only runtime flags supported by every relevant selected kernel."""
    flags = []
    embeddings = tuple(call for call in calls if call["family"] == "embedding")
    if embeddings and all(call.get("weight_encoding") in {"Q8_0", "Q6_K"} for call in embeddings):
        flags.append("embedding-panels/v1")
    if calls and all(
        call["family"] in _ROW_LOCAL_FAMILIES or (call["family"], call["variant"]) in _VALID_ROWS_KERNELS
        for call in calls
    ):
        flags.append("valid-rows/v1")
    return flags


def execution_plan(flags: list[str]) -> dict[str, object]:
    """Describe the emitted sequential schedule using the existing attestation schema."""
    return {
        "schema": "hexagon-execution-plan/v1",
        "launch_flags": flags,
        "skip_head_events": [],
        "call_fusions": [],
        "weight_prefetches": [],
        "paired_epilogues": [],
        "hc_inject_matrices": 0,
        "moe_rows": [],
    }


def require_vector_kernels(calls: Sequence[HexagonCall], stage: str) -> None:
    # The remaining Hexagon templates can take scalar paths. A strict build
    # needs an explicit no-fallback contract before admitting those selections.
    proven_vector = {("routed_experts", "hvx")}
    unchecked = [call.get("symbol", call["family"]) for call in calls
                 if (call["family"], call["variant"]) not in proven_vector]
    if unchecked:
        listed = ", ".join(unchecked[:8])
        raise CodegenError(f"{len(unchecked)} call(s) have no guaranteed Hexagon vector kernel: {listed}.",
                           stage=stage)
