# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT target facade for an AMD RDNA3.5 (gfx1151 / Radeon 8060S) machine."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.targets.base import register_builtin_target
from flagmega.compiler.core.targets.options import FttTargetOptions
from flagmega.compiler.core.targets.plugin import ConfiguredTarget
from flagmega.compiler.targets.amd.machine import AmdGfx1151Machine
from flagmega.ir import Placement


@register_builtin_target
class AmdGfx1151Target(ConfiguredTarget):
    name = "amd-gfx1151"
    policy_version = "pyftt-amd-gfx1151/v0"
    codegen_platform = "amd"
    codegen_architecture = "gfx1151"
    enable_multi_token_head_tasks = True

    def __init__(self, capability=None, *, options: FttTargetOptions | None = None,
                 triton_implementation_model=None, **policies) -> None:
        machine = AmdGfx1151Machine(capability, implementation_model=triton_implementation_model)
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            triton_implementation_model=triton_implementation_model,
            **policies,
        )

    def implementation_catalog(self, backend_name: str | None = None):
        selected = self.codegen_backend if backend_name is None else backend_name
        if selected == "cpp":
            return super().implementation_catalog("triton")
        return super().implementation_catalog(backend_name)

    def with_placement(self, placement: Placement) -> AmdGfx1151Target:
        """Return the same RDNA policy with one explicit block placement."""
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return type(self)(
            self.machine.capability,
            options=replace(self.options, placements=(placement,)),
            triton_implementation_model=self.triton_implementation_model,
        )
