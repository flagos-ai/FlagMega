# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT facade for a minimal Hygon HCU pure-Triton POC target."""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import Placement
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.hcu.capability import HcuCapability
from flagmega.targets.hcu.machine import HcuMachine
from flagmega.targets.ftt.pyftt import PyFttTarget


class HcuTarget(PyFttTarget):
    """HCU POC target: portable Triton only, ordinary launch, no TLE-heavy catalog."""

    name = "hcu"
    policy_version = "pyftt-hcu/v0"
    codegen_platform = "hcu"
    codegen_architecture = "generic"

    def __init__(
        self,
        capability: HcuCapability | None = None,
        *,
        options: FttTargetOptions | None = None,
        triton_implementation_model=None,
        **policies,
    ) -> None:
        machine = HcuMachine(capability, implementation_model=triton_implementation_model)
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            triton_implementation_model=triton_implementation_model,
            **policies,
        )

    def with_placement(self, placement: Placement) -> "HcuTarget":
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return type(self)(
            self.machine.capability,
            options=replace(self.options, placements=(placement,)),
            triton_implementation_model=self.triton_implementation_model,
        )


__all__ = ["HcuTarget"]
