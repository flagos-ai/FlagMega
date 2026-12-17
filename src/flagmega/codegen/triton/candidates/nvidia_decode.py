# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native NVIDIA decode candidate registries."""

def sm90_pdl_selection_policy(workspace_annotator):
    from flagmega.codegen.triton.candidates import default_triton_candidate_registry
    from flagmega.codegen.triton.candidates.attention.sm90_pdl_frontend import (
        RmsQkvProjCandidateProvider,
        RopeKvCacheGqaDecodeCandidateProvider,
    )
    from flagmega.codegen.triton.selection import TritonTirSelectionPolicy

    registry = default_triton_candidate_registry()
    registry.add(RmsQkvProjCandidateProvider())
    registry.add(RopeKvCacheGqaDecodeCandidateProvider())
    return TritonTirSelectionPolicy(workspace_annotator, registry)


def sm120_selection_policy(workspace_annotator, *, ordinary, has_fused_norm, has_gqa, has_gdn_fused):
    from flagmega.codegen.triton.candidates import default_triton_candidate_registry
    from flagmega.codegen.triton.candidates.attention.gqa_decode_attn import GqaDecodeCandidateProvider
    from flagmega.codegen.triton.candidates.norm.norm_q8_sm120 import (
        Sm120NormApplyCandidateProvider,
        Sm120NormQ8CandidateProvider,
        Sm120NormStatsCandidateProvider,
    )
    from flagmega.codegen.triton.candidates.quantized.iq4_q8_sm120 import Sm120Iq4Q8CandidateProvider
    from flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8 import GdnFusedQ8CandidateProvider
    from flagmega.codegen.triton.selection import TritonTirSelectionPolicy

    registry = default_triton_candidate_registry(
        add_norm_stats_provider=Sm120NormQ8CandidateProvider() if ordinary or has_fused_norm else None,
        norm_stats_provider=Sm120NormStatsCandidateProvider() if ordinary else None,
        norm_apply_provider=Sm120NormApplyCandidateProvider() if ordinary else None,
    )
    registry.add(Sm120Iq4Q8CandidateProvider())
    if ordinary or has_gqa:
        registry.add(GqaDecodeCandidateProvider())
    if ordinary or has_gdn_fused:
        registry.add(GdnFusedQ8CandidateProvider())
    selection = TritonTirSelectionPolicy(workspace_annotator, registry)
    return selection
