# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native NVIDIA decode candidate registries."""

def sm120_selection_policy(workspace_annotator, *, ordinary, has_gqa):
    from flagmega.codegen.triton.candidates import default_triton_candidate_registry
    from flagmega.codegen.triton.candidates.attention.gqa_decode_attn import GqaDecodeCandidateProvider
    from flagmega.codegen.triton.selection import TritonTirSelectionPolicy

    registry = default_triton_candidate_registry(
    )
    if ordinary or has_gqa:
        registry.add(GqaDecodeCandidateProvider())
    selection = TritonTirSelectionPolicy(workspace_annotator, registry)
    return selection
