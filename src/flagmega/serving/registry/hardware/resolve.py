# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime hardware model detection, alias resolution, and exact card-model matching."""

from __future__ import annotations

from typing import Any

from flagmega.serving.registry.hardware.catalog import _ALIAS_LOOKUP as _ALIAS_LOOKUP
from flagmega.serving.registry.hardware.catalog import _ARCH_ONLY_EXAMPLES as _ARCH_ONLY_EXAMPLES
from flagmega.serving.registry.hardware.catalog import _CUDA_CC_NAME_MATCHERS as _CUDA_CC_NAME_MATCHERS
from flagmega.serving.registry.hardware.catalog import _KNOWN_HARDWARE as _KNOWN_HARDWARE
from flagmega.serving.registry.hardware.catalog import _QUALCOMM_NAME_MATCHERS as _QUALCOMM_NAME_MATCHERS
from flagmega.serving.registry.hardware.catalog import _ROCM_NAME_MATCHERS as _ROCM_NAME_MATCHERS

# Canonical card model SKU -> (vendor, target_arch, arch, aliases)
from flagmega.serving.registry.hardware.catalog import HardwareProfile as HardwareProfile
from flagmega.serving.registry.hardware.catalog import _build_alias_lookup as _build_alias_lookup
from flagmega.serving.registry.hardware.catalog import _compact_token as _compact_token
from flagmega.serving.registry.hardware.catalog import canonicalize_hardware_id as canonicalize_hardware_id
from flagmega.serving.registry.hardware.catalog import known_hardware_models as known_hardware_models
from flagmega.serving.registry.hardware.catalog import normalize_token as normalize_token
from flagmega.serving.registry.hardware.catalog import parse_hardware_spec as parse_hardware_spec
from flagmega.serving.registry.hardware.detection import _detect_cix_p1 as _detect_cix_p1
from flagmega.serving.registry.hardware.detection import _detect_spacemit_k3 as _detect_spacemit_k3
from flagmega.serving.registry.hardware.detection import detect_hardware as detect_hardware
from flagmega.serving.registry.hardware.selection import select_matching_variant as select_matching_variant


def _default_device_for_vendor(vendor: str) -> str:
    if vendor in {"nvidia", "amd", "iluvatar"}:
        return "cuda:0"
    if vendor == "ascend":
        return "npu:0"
    if vendor == "qualcomm":
        return "hexagon:0"
    return "cpu"

def resolve_hardware(
    *,
    hardware: str | None = None,
    device: str | None = None,
    torch_module: Any = None,
) -> HardwareProfile:
    """Resolve an exact hardware card model from explicit --hardware or live auto-detection."""
    explicit_hardware = None if hardware in (None, "", "auto") else hardware
    explicit_device = None if device in (None, "", "auto") else device

    if explicit_hardware is None:
        return detect_hardware(explicit_device, torch_module=torch_module)

    vendor, canonical_target, arch, hardware_id = parse_hardware_spec(explicit_hardware)
    resolved_device = explicit_device or _default_device_for_vendor(vendor)
    return HardwareProfile(
        vendor=vendor,
        target=canonical_target,
        hardware=hardware_id,
        arch=arch,
        device=resolved_device,
        detected=False,
    )

__all__ = [
    "HardwareProfile",
    "canonicalize_hardware_id",
    "detect_hardware",
    "known_hardware_models",
    "normalize_token",
    "parse_hardware_spec",
    "resolve_hardware",
    "select_matching_variant",
]
