# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for norm distribution candidates."""

from flagmega.passes.auto_distributed._providers_norm import (
    AddNormStatsCandidateProvider as AddNormStatsCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_norm import (
    BindNormStatsCandidateProvider as BindNormStatsCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_norm import (
    GatedNormApplyCandidateProvider as GatedNormApplyCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_norm import (
    NormApplyCandidateProvider as NormApplyCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_norm import (
    NormStatsCandidateProvider as NormStatsCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_norm import (
    _candidate_distributed_inputs as _candidate_distributed_inputs,
)
from flagmega.passes.auto_distributed._providers_norm import (
    _local_elements as _local_elements,
)
from flagmega.passes.auto_distributed._providers_norm import (
    _normalize_axis as _normalize_axis,
)
from flagmega.passes.auto_distributed._providers_norm import (
    _type_local_elements as _type_local_elements,
)
from flagmega.passes.auto_distributed._providers_norm import (
    _typed_node as _typed_node,
)
