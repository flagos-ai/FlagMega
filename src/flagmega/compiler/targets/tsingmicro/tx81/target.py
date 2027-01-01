# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target for the FlagTree TX81 backend."""

from dataclasses import dataclass, replace

from flagmega.compiler.core.passes.distributed.search.independent_task_domain import (
    lower_ordinary_decode,
    supports_ordinary_dense_decode,
)
from flagmega.compiler.core.targets.base import register_builtin_target
from flagmega.compiler.core.targets.options import FttTargetOptions
from flagmega.compiler.core.targets.plugin import ConfiguredTarget
from flagmega.compiler.targets.tsingmicro.capability import TsingmicroTx81Capability
from flagmega.compiler.targets.tsingmicro.machine import TsingmicroTx81Machine
from flagmega.ir import Placement


@dataclass(frozen=True)
class TsingmicroExecutionDomainPolicy:
    """TX81 admits ordinary decode; cooperative grid barriers are unavailable."""

    target: "TsingmicroTx81Target"

    def supports_ordinary_dense_decode(self, module):
        return supports_ordinary_dense_decode(module, self.target)

    def supports_ordinary_decode(self, module):
        return self.supports_ordinary_dense_decode(module)

    def prepare_ordinary_decode_graph(self, module):
        return lower_ordinary_decode(module, admit=self.supports_ordinary_decode)


@register_builtin_target
class TsingmicroTx81Target(ConfiguredTarget):
    name = "tsingmicro-tx81"
    policy_version = "pyftt-tsingmicro-tx81/v1"
    ordinary_decode = False

    def __init__(self, capability: TsingmicroTx81Capability | None = None, *,
                 options: FttTargetOptions | None = None, triton_implementation_model=None, **policies):
        machine = TsingmicroTx81Machine(capability, implementation_model=triton_implementation_model)
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=options or machine.default_ftt_options(),
            triton_implementation_model=triton_implementation_model,
            **policies,
        )

    @property
    def execution_domain_policy(self):
        return TsingmicroExecutionDomainPolicy(self)

    def plan_execution_programs(self, module, kernels):
        # TX81 keeps one entry call graph; device functions are ordered inside it.
        return module

    def with_placement(self, placement: Placement) -> "TsingmicroTx81Target":
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return type(self)(
            self.machine.capability,
            options=replace(self.options, placements=(placement,)),
            triton_implementation_model=self.triton_implementation_model,
        )
