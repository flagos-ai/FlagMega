# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One immutable compiler invocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from flagmega.compiler.core.diagnostics import DiagnosticSession
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.core.stages import Stage, StageRegistry
from flagmega.contracts.codegen import CodegenBackend
from flagmega.contracts.target import Target

if TYPE_CHECKING:
    from flagmega.hosting.compiler_host import CompilerHost


@dataclass(frozen=True)
class CompileSession:
    host: CompilerHost
    options: CompileOptions
    target: Target
    codegen_backend: CodegenBackend | None
    diagnostics: DiagnosticSession

    @property
    def stages(self) -> StageRegistry:
        extend = getattr(self.target, "extend_stages", None)
        return self.host.stages if extend is None else StageRegistry(extend(self.host.stages.stages))

    def resolve_stage(self, name: str) -> Stage:
        return self.stages.get(name)
