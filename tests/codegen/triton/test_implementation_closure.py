# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.kernel_call_renderers import _FAMILY_ENCODERS
from flagmega.codegen.triton.templates import (
    KernelTemplateSpec,
    TritonTemplateRegistry,
)
from flagmega.targets.portable_triton_implementations import (
    portable_triton_implementation_model, )


def test_every_catalog_implementation_has_a_renderer_and_resolvable_template():
    registry = TritonTemplateRegistry()
    for implementation in portable_triton_implementation_model().implementations:
        assert implementation.family in _FAMILY_ENCODERS, implementation.id
        assert registry.resolve(KernelTemplateSpec(
            implementation.family,
            implementation.variant,
            "nvidia",
            "sm90",
        ))


def test_nvidia_models_keep_every_standalone_phase_registration():
    from flagmega.targets.nvidia.gdn import r004_reference_implementations
    from flagmega.targets.nvidia.machine import NvidiaSm89Machine, NvidiaSm90Machine
    from flagmega.targets.nvidia_sm120 import NvidiaSm120Machine

    standalone = {item.id for item in r004_reference_implementations()}
    assert not standalone.intersection(item.id for item in portable_triton_implementation_model().implementations)
    for machine in (NvidiaSm89Machine(), NvidiaSm90Machine(), NvidiaSm120Machine()):
        assert standalone <= {item.id for item in machine.triton_implementation_model().implementations}
