# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for norm distribution candidates."""

from flagmega.passes.auto_distributed._providers_norm import (
    NormStatsCandidateProvider as NormStatsCandidateProvider,
    NormApplyCandidateProvider as NormApplyCandidateProvider,
    GatedNormApplyCandidateProvider as GatedNormApplyCandidateProvider,
    BindNormStatsCandidateProvider as BindNormStatsCandidateProvider,
    AddNormStatsCandidateProvider as AddNormStatsCandidateProvider,
    _typed_node as _typed_node,
    _candidate_distributed_inputs as _candidate_distributed_inputs,
    _normalize_axis as _normalize_axis,
    _local_elements as _local_elements,
    _type_local_elements as _type_local_elements,
)
