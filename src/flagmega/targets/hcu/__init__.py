# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hygon HCU target package (pure-Triton POC)."""

from flagmega.targets.hcu.capability import HcuCapability
from flagmega.targets.hcu.machine import HcuMachine, hcu_portable_triton_implementation_model

__all__ = [
    "HcuCapability",
    "HcuMachine",
    "hcu_portable_triton_implementation_model",
]
