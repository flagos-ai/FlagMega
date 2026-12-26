# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA SM90 Triton catalog."""

from dataclasses import replace
from functools import lru_cache

from flagmega.codegen.triton.catalogs.matmul.split_n_gemv import split_n_fp32_gemv_implementations
from flagmega.codegen.triton.catalogs.platforms.nvidia.common import _ordinary_portable_model


@lru_cache(maxsize=2)
def _sm90_implementation_model(*, hopper_decode=True):
    base = _ordinary_portable_model()
    if not hopper_decode:
        return base
    implementations = tuple(
        replace(value, parameters={**value.parameters, "bounded_accurate_trig": True})
        if value.family == "rotary_embedding" else value
        for value in base.implementations
    )
    return replace(base, name="nvidia-sm90/v1", implementations=(
        *implementations, *split_n_fp32_gemv_implementations(),
    ))
