# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for moe distribution candidates."""

from flagmega.passes.auto_distributed._providers_moe import (
    _axis_policies as _axis_policies,
    _candidate as _candidate,
    _source_tensors as _source_tensors,
    RoutedBankGateUpCandidateProvider as RoutedBankGateUpCandidateProvider,
    RoutedBankDownCandidateProvider as RoutedBankDownCandidateProvider,
    GatedBlockScaledMatMulCandidateProvider as GatedBlockScaledMatMulCandidateProvider,
    SparseExpertsGateUpCandidateProvider as SparseExpertsGateUpCandidateProvider,
    SparseExpertsDownCandidateProvider as SparseExpertsDownCandidateProvider,
    SparseExpertsDispatchCandidateProvider as SparseExpertsDispatchCandidateProvider,
    PartitionedSparseExpertsDownCandidateProvider as PartitionedSparseExpertsDownCandidateProvider,
    SparseExpertsCombineCandidateProvider as SparseExpertsCombineCandidateProvider,
)
