# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime hardware model detection, alias resolution, and exact card-model matching."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.errors import ArtifactError

# Canonical card model SKU -> (vendor, target_arch, arch, aliases)
_KNOWN_HARDWARE: Mapping[str, tuple[str, str, str, tuple[str, ...]]] = {
    "nvidia-rtx5060ti": ("nvidia", "nvidia-sm120", "sm120", ("rtx5060ti", "5060ti", "rtx-5060-ti", "5060-ti")),
    "nvidia-rtx5070": ("nvidia", "nvidia-sm120", "sm120", ("rtx5070", "5070", "rtx-5070")),
    "nvidia-rtx5070ti": ("nvidia", "nvidia-sm120", "sm120", ("rtx5070ti", "5070ti", "rtx-5070-ti")),
    "nvidia-rtx5080": ("nvidia", "nvidia-sm120", "sm120", ("rtx5080", "5080", "rtx-5080")),
    "nvidia-rtx5090": ("nvidia", "nvidia-sm120", "sm120", ("rtx5090", "5090", "rtx-5090")),
    "nvidia-rtxpro6000": ("nvidia", "nvidia-sm120", "sm120", ("rtxpro6000", "rtx-pro-6000", "pro6000")),
    "nvidia-h800-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h800", "h800", "h800-sxm")),
    "nvidia-h100-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h100", "h100", "h100-sxm")),
    "nvidia-h200-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h200", "h200", "h200-sxm")),
    "nvidia-h20-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h20", "h20", "h20-sxm")),
    "nvidia-rtx4090": ("nvidia", "nvidia-sm89", "sm89", ("rtx4090", "4090", "rtx-4090")),
    "nvidia-l40s": ("nvidia", "nvidia-sm89", "sm89", ("l40s",)),
    "nvidia-l40": ("nvidia", "nvidia-sm89", "sm89", ("l40",)),
    "amd-r9700": ("amd", "amd-gfx1201", "gfx1201", ("r9700", "radeon-ai-pro-r9700")),
    "amd-rx9070xt": ("amd", "amd-gfx1201", "gfx1201", ("rx9070xt", "9070xt", "rx-9070-xt")),
    "amd-w7900": ("amd", "amd-gfx1100", "gfx1100", ("w7900", "radeon-pro-w7900")),
    "amd-rx7900xtx": ("amd", "amd-gfx1100", "gfx1100", ("rx7900xtx", "7900xtx", "rx-7900-xtx")),
    "amd-ryzen-ai-max-395": (
        "amd",
        "amd-gfx1151",
        "gfx1151",
        ("ryzen-ai-max-395", "ryzen-ai-max-plus-395", "radeon-8060s", "8060s"),
    ),
    "ascend-910c-24aic": ("ascend", "ascend-910", "910", ("ascend-910c", "910c")),
    "ascend-910b-24aic": ("ascend", "ascend-910", "910", ("ascend-910b", "910b", "910b-24aic")),
    "ascend-910b-20aic": ("ascend", "ascend-910", "910", ("910b-20aic",)),
    "iluvatar-mr100": ("iluvatar", "iluvatar-mr100", "ivcore11", ("mr100", "mr-v100", "iluvatar-mr-v100")),
    "iluvatar-bi-v150": ("iluvatar", "iluvatar-bi-v150", "bi-v150", ("bi-v150", "biv150")),
    "qualcomm-x2-elite-extreme": (
        "qualcomm",
        "hexagon-v81",
        "v81",
        ("x2-elite-extreme", "x2ee", "x2e94100", "snapdragon-x2-elite-extreme"),
    ),
    "qualcomm-x2-elite": (
        "qualcomm",
        "hexagon-v81",
        "v81",
        ("x2-elite", "x2e", "x2e88100", "snapdragon-x2-elite"),
    ),
    "armv9-cix-p1": ("cix", "cpu-aarch64", "armv9", ("cix-p1",)),
    "spacemit-k3": ("spacemit", "spacemit-k3", "k3", ("k3", "spacemit-k3-pico-itx")),
}

# Architecture-only tokens that cannot uniquely identify a card model.
_ARCH_ONLY_EXAMPLES: Mapping[str, tuple[str, ...]] = {
    "nvidia-sm120": ("nvidia-rtx5060ti", "nvidia-rtx5090"),
    "sm120": ("nvidia-rtx5060ti", "nvidia-rtx5090"),
    "nvidia-sm90": ("nvidia-h800-sxm", "nvidia-h100-sxm", "nvidia-h20-sxm"),
    "sm90": ("nvidia-h800-sxm", "nvidia-h100-sxm", "nvidia-h20-sxm"),
    "nvidia-sm89": ("nvidia-rtx4090", "nvidia-l40s"),
    "sm89": ("nvidia-rtx4090", "nvidia-l40s"),
    "amd-gfx1201": ("amd-r9700", "amd-rx9070xt"),
    "gfx1201": ("amd-r9700", "amd-rx9070xt"),
    "amd-gfx1100": ("amd-w7900", "amd-rx7900xtx"),
    "gfx1100": ("amd-w7900", "amd-rx7900xtx"),
    "amd-gfx1151": ("amd-ryzen-ai-max-395",),
    "gfx1151": ("amd-ryzen-ai-max-395",),
    "ascend-910": ("ascend-910b-24aic", "ascend-910b-20aic", "ascend-910c-24aic"),
    "hexagon-v81": ("qualcomm-x2-elite-extreme", "qualcomm-x2-elite"),
    "hexagon-v73": ("qualcomm-x2-elite-extreme", "qualcomm-x2-elite"),
}

_CUDA_CC_NAME_MATCHERS: tuple[tuple[tuple[int, int], str, str, int | None], ...] = (
    ((12, 0), r"\b5060\s*ti\b", "nvidia-rtx5060ti", 36),
    ((12, 0), r"\b5090\b", "nvidia-rtx5090", 170),
    ((12, 0), r"\b5080\b", "nvidia-rtx5080", None),
    ((12, 0), r"\b5070\s*ti\b", "nvidia-rtx5070ti", None),
    ((12, 0), r"\b5070\b", "nvidia-rtx5070", None),
    ((12, 0), r"\bpro\s*6000\b", "nvidia-rtxpro6000", None),
    ((9, 0), r"\bh800\b", "nvidia-h800-sxm", 132),
    ((9, 0), r"\bh200\b", "nvidia-h200-sxm", None),
    ((9, 0), r"\bh20\b", "nvidia-h20-sxm", 78),
    ((9, 0), r"\bh100\b", "nvidia-h100-sxm", None),
    ((8, 9), r"\b4090\b", "nvidia-rtx4090", 128),
    ((8, 9), r"\bl40s\b", "nvidia-l40s", None),
    ((8, 9), r"\bl40\b", "nvidia-l40", None),
)

_ROCM_NAME_MATCHERS: tuple[tuple[str, str], ...] = (
    (r"\br9700\b", "amd-r9700"),
    (r"\b9070\s*xt\b", "amd-rx9070xt"),
    (r"\bw7900\b", "amd-w7900"),
    (r"\b7900\s*xtx\b", "amd-rx7900xtx"),
    (r"\b8060s\b", "amd-ryzen-ai-max-395"),
    (r"\bryzen\s+ai\s+max(?:\s*\+)?\s+395\b", "amd-ryzen-ai-max-395"),
)

_QUALCOMM_NAME_MATCHERS: tuple[tuple[str, str], ...] = (
    (r"\bx2e94100\b|\bx2\s+elite\s+extreme\b", "qualcomm-x2-elite-extreme"),
    (r"\bx2e88100\b|\bx2\s+elite\b", "qualcomm-x2-elite"),
)

def normalize_token(value: str) -> str:
    """Normalize hardware identifiers into lowercase hyphen-separated form."""
    return re.sub(r"[^a-z0-9]+", "-", value.strip().casefold()).strip("-")

def _compact_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.strip().casefold())

def _build_alias_lookup() -> dict[str, tuple[str, str, str, str]]:
    lookup: dict[str, tuple[str, str, str, str]] = {}
    for canonical, (vendor, target, arch, aliases) in _KNOWN_HARDWARE.items():
        entry = (vendor, target, arch, canonical)
        for token in (canonical, *aliases):
            lookup[normalize_token(token)] = entry
            lookup[_compact_token(token)] = entry
    return lookup

_ALIAS_LOOKUP = _build_alias_lookup()

def known_hardware_models() -> tuple[str, ...]:
    """Return all registered canonical hardware card model IDs."""
    return tuple(sorted(_KNOWN_HARDWARE))

@dataclass(frozen=True)
class HardwareProfile:
    """Detected or explicitly requested hardware card model for artifact selection."""

    vendor: str
    target: str
    hardware: str
    arch: str
    device: str
    device_name: str | None = None
    sm_count: int | None = None
    vram_bytes: int | None = None
    compute_capability: tuple[int, int] | None = None
    detected: bool = False

    def match_keys(self) -> tuple[str, ...]:
        """Return ordered card-model match keys (never bare architecture targets)."""
        keys: list[str] = []
        known = _KNOWN_HARDWARE.get(self.hardware)
        candidates = [self.hardware]
        if known is not None:
            candidates.extend(known[3])
        for item in candidates:
            norm = normalize_token(item)
            if norm and norm not in keys:
                keys.append(norm)
        return tuple(keys)

    def to_dict(self) -> dict[str, object]:
        return {
            "vendor": self.vendor,
            "target": self.target,
            "hardware": self.hardware,
            "arch": self.arch,
            "device": self.device,
            "device_name": self.device_name,
            "sm_count": self.sm_count,
            "vram_bytes": self.vram_bytes,
            "compute_capability": list(self.compute_capability) if self.compute_capability is not None else None,
            "detected": self.detected,
            "match_keys": list(self.match_keys()),
        }

def parse_hardware_spec(hardware: str) -> tuple[str, str, str, str]:
    """Resolve an explicit hardware card model to (vendor, target, arch, hardware_id).

    Architecture-only targets (such as ``nvidia-sm120`` or ``nvidia-sm90``) are rejected
    because FlagMega artifacts are compiled for a specific card model (SM count, VRAM,
    placement, and staging plan).
    """
    norm = normalize_token(hardware)
    compact = _compact_token(hardware)
    if norm in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[norm]
    if compact in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[compact]
    if norm in _ARCH_ONLY_EXAMPLES:
        examples = ", ".join(_ARCH_ONLY_EXAMPLES[norm])
        raise ArtifactError(
            f"{hardware!r} is an architecture target, not a specific hardware card model. "
            f"Specify an exact card model instead (for example: {examples})."
        )
    raise ArtifactError(
        f"Unknown hardware card model {hardware!r}. "
        f"Supported card models: {', '.join(known_hardware_models())}."
    )

def canonicalize_hardware_id(hardware: str) -> str | None:
    """Return the canonical card model ID if known, otherwise None."""
    norm = normalize_token(hardware)
    compact = _compact_token(hardware)
    entry = _ALIAS_LOOKUP.get(norm) or _ALIAS_LOOKUP.get(compact)
    return None if entry is None else entry[3]

