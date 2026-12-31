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
