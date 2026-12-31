# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Graph admission policies backed by the selected implementation catalog."""

from dataclasses import dataclass

from flagmega.compiler.core.passes.distributed.search.independent_task_domain import (
    lower_ordinary_decode,
    ordinary_decode_is_profitable,
    supports_ordinary_dense_decode,
)
from flagmega.contracts.target import Target


@dataclass(frozen=True)
class FttExecutionDomainPolicy:
    target: Target

    def supports_ordinary_dense_decode(self, module):
        return supports_ordinary_dense_decode(module, self.target)

    def supports_ordinary_decode(self, module):
        return self.supports_ordinary_dense_decode(module) and ordinary_decode_is_profitable(module, self.target)

    def prepare_ordinary_decode_graph(self, module):
        return lower_ordinary_decode(module, admit=self.supports_ordinary_decode)

    def prepare_cooperative_distribution_domains(self, module):
        """Ask the backend for cooperative tasks when the grid can host them."""
        target = self.target
        if (
            target.codegen_backend not in (None, "triton")
            or module.metadata.get("single_gpu_ordinary_decode") is True
            or not target.capability.supports(("cooperative_grid", "grid_sync"))
            or not all(placement.physical_level_size("b") > 1 for placement in target.options.placements)
        ):
            return module
        prepare = getattr(target.tir_selection_policy, "prepare_distribution_domains", None)
        return module if prepare is None else prepare(module, target.implementation_catalog())
