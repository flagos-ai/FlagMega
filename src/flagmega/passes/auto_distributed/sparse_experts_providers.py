# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for moe distribution candidates."""

from flagmega.passes.auto_distributed._providers_moe import (
    GatedBlockScaledMatMulCandidateProvider as GatedBlockScaledMatMulCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    PartitionedSparseExpertsDownCandidateProvider as PartitionedSparseExpertsDownCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    RoutedBankDownCandidateProvider as RoutedBankDownCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    RoutedBankGateUpCandidateProvider as RoutedBankGateUpCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    SparseExpertsCombineCandidateProvider as SparseExpertsCombineCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    SparseExpertsDispatchCandidateProvider as SparseExpertsDispatchCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    SparseExpertsDownCandidateProvider as SparseExpertsDownCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    SparseExpertsGateUpCandidateProvider as SparseExpertsGateUpCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_moe import (
    _axis_policies as _axis_policies,
)
from flagmega.passes.auto_distributed._providers_moe import (
    _candidate as _candidate,
)
from flagmega.passes.auto_distributed._providers_moe import (
    _source_tensors as _source_tensors,
)
