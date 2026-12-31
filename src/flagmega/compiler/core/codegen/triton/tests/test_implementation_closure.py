# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.core.codegen.triton.families.bindings.common import _FAMILY_ENCODERS
from flagmega.compiler.core.codegen.triton.templates import (
    KernelTemplateSpec,
    TritonTemplateRegistry,
)
from flagmega.compiler.core.codegen.triton.families.selection.loader import (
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


def test_nvidia_models_keep_portable_gdn_registrations_and_drop_standalone_phases():
    from flagmega.compiler.targets.nvidia.machine import NvidiaSm89Machine, NvidiaSm90Machine
    from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Machine

    portable = portable_triton_implementation_model()
    gdn = {item.id for item in portable.implementations if item.family in {"gdn_convolution", "gated_delta_net"}}
    assert {"tir.gdn_convolution.persistent", "tir.gated_delta_net.portable"} <= gdn
    models = (
        portable,
        NvidiaSm89Machine().triton_implementation_model(),
        NvidiaSm90Machine().triton_implementation_model(),
        NvidiaSm120Machine().triton_implementation_model(),
    )
    for model in models:
        assert gdn <= {item.id for item in model.implementations}, model.name
        assert not [
            item.id for item in model.implementations
            if {"standalone_schema", "standalone_module"}.intersection(item.contract)
        ], model.name
