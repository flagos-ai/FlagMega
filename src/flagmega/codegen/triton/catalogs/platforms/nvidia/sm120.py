# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Triton catalog assembled from declarative target TOML capabilities."""

from dataclasses import replace

from flagmega.abi.programs.shared_pipeline import bound_transfer_pipeline_to_shared_memory
from flagmega.codegen.triton.catalogs.recurrent.gdn import gdn_sm120_implementations
from flagmega.codegen.triton.families.bindings.sampling.platforms.nvidia.sm120.greedy_sample import (
    IMPLEMENTATION as GREEDY_SAMPLE,
)
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import implementations as projections
from flagmega.codegen.triton.implementation import implementations_from_specs


def sm120_catalog(base, capability, *, hardware=None):
    toml_impls = implementations_from_specs(hardware.implementations) if hardware is not None else ()
    implementations = tuple(
        bound_transfer_pipeline_to_shared_memory(value, capability)
        for value in (
            *base.implementations,
            *projections(),
            *gdn_sm120_implementations(),
            *toml_impls,
            GREEDY_SAMPLE,
        )
    )
    preferences = {
        **base.preferences,
        "greedy_sample": ("tir.greedy_sample.sm120_two_pass", *base.preferences.get("greedy_sample", ())),
    }
    return replace(base, name="nvidia-sm120/v1", implementations=implementations, preferences=preferences)
