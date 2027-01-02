# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared platform, quantization, naming, and source-root vocabularies."""

from __future__ import annotations

from pathlib import Path

FTT_ARCH = Path("include/ftt/arch")

ALLOWED_VENDORS: dict[str, frozenset[str]] = {
    "nvidia": frozenset({"sm89", "sm90", "sm120", "common"}),
    "amd": frozenset({"gfx1100", "gfx1151", "gfx1201", "common"}),
    "ascend": frozenset({"c220", "common"}),
    "enflame": frozenset({"gcu400", "common"}),
    "iluvatar": frozenset({"bi_v150", "mr100", "common"}),
    "canaan": frozenset({"k230", "common"}),
    "espressif": frozenset({"esp32p4", "common"}),
    "hexagon": frozenset({"v73", "v81", "common"}),
    "spacemit": frozenset({"k3", "common"}),
    "listenai": frozenset({"nebula", "common"}),
    "tsingmicro": frozenset({"tx81", "common"}),
    "riscv64": frozenset({"rvv"}),
    "cpu": frozenset({"aarch64", "common"}),
    "cpu_worker": frozenset({"aarch64", "common"}),
}

DEPRECATED_PLATFORM_TOKENS = frozenset({"corex", "ascend_910"})
PLATFORM_TOKENS = frozenset({
    "nvidia", "amd", "ascend", "enflame", "iluvatar", "corex", "espressif", "esp32p4", "spacemit", "k3",
    "sm89", "sm90", "sm120", "gfx1100", "gfx1151", "gfx1201", "c220", "gcu400", "bi_v150",
    "listenai", "nebula", "tsingmicro", "tx81", "canaan", "k230",
})
QUANTIZATION_FORMATS = frozenset({
    "block_fp8", "iq4_xs", "iq4_xs_q8_1", "nvfp4", "q4_0", "q4_0x8", "q5_k", "q6_k", "q6_k_q8_1", "q8_0", "q8_1",
})
NATIVE_SUFFIXES = frozenset({".cu", ".cuh", ".cpp", ".h", ".hpp"})
TRANSFORM_VERBS = frozenset({
    "absorb", "bind", "canonicalize", "combine", "commute", "decompose",
    "eliminate", "fold", "form", "fuse", "hoist", "insert", "lift", "lower",
    "materialize", "outline", "pack", "plan", "prepare", "promote", "propagate",
    "rewrite", "route", "sink", "specialize", "split", "thread",
})


def matches_module(name: str, prefix: str) -> bool:
    """Return True if dotted module ``name`` equals ``prefix`` or is a submodule of it."""
    return name == prefix or name.startswith(prefix + ".")


def is_op_enumeration(parts: tuple[str, ...]) -> bool:
    """Return True for operator enumeration directories exempt from flat-file caps."""
    if parts[:2] == ("compiler", "core") and len(parts) > 2:
        logical = parts[2:]
    elif parts[:1] == ("compiler",) and len(parts) > 1:
        logical = parts[1:]
    else:
        logical = parts
    return (
        logical[:2] == ("ir", "ops")
        or (logical[:1] == ("dialects",) and logical[-1] == "ops")
        or logical == ("dialects", "ftt", "rules", "vectorize", "propagation")
    )


__all__ = [
    "ALLOWED_VENDORS",
    "DEPRECATED_PLATFORM_TOKENS",
    "FTT_ARCH",
    "NATIVE_SUFFIXES",
    "PLATFORM_TOKENS",
    "QUANTIZATION_FORMATS",
    "TRANSFORM_VERBS",
    "is_op_enumeration",
    "matches_module",
]
