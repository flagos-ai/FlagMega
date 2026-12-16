# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Minimal Hygon HCU capability for a pure-Triton POC target."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from flagmega.errors import IRSchemaError


@dataclass(frozen=True)
class HcuCapability:
    """Conservative HCU feature set: no TMA / WGMMA / cooperative / warp-spec."""

    arch: str = "generic"
    warp_size: int = 64
    max_threads_per_block: int = 1024
    max_threads_per_sm: int = 2048
    max_registers_per_sm: int = 65536
    max_shared_memory_bytes: int = 65536
    supports_wmma: bool = False
    supports_fp8: bool = False
    supports_fp8_mma: bool = False
    supports_async_copy: bool = False
    supports_cooperative_grid: bool = False
    supports_tma: bool = False
    supports_warp_specialize: bool = False
    supports_grid_sync: bool = False
    supports_mma_v3: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.arch, str) or not self.arch:
            raise IRSchemaError("HcuCapability requires a non-empty arch string.")
        for name in (
            "warp_size",
            "max_threads_per_block",
            "max_threads_per_sm",
            "max_registers_per_sm",
            "max_shared_memory_bytes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise IRSchemaError(f"HcuCapability {name} must be positive.")

    @property
    def package_profile(self) -> str:
        return f"hcu-{self.arch}"

    @property
    def features(self) -> frozenset[str]:
        values = set()
        for enabled, name in (
            (self.supports_wmma, "wmma"),
            (self.supports_fp8, "fp8"),
            (self.supports_fp8_mma, "fp8_mma"),
            (self.supports_async_copy, "async_copy"),
            (self.supports_cooperative_grid, "cooperative_grid"),
            (self.supports_tma, "tma"),
            (self.supports_warp_specialize, "warp_specialize"),
            (self.supports_grid_sync, "grid_sync"),
            (self.supports_mma_v3, "mma_v3"),
        ):
            if enabled:
                values.add(name)
        return frozenset(values)

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        required = {str(value) for value in requirements}
        return tuple(sorted(required - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {
            "schema": "flagmega.hcu-capability/v0",
            "arch": self.arch,
            "warp_size": self.warp_size,
            "max_threads_per_block": self.max_threads_per_block,
            "max_threads_per_sm": self.max_threads_per_sm,
            "max_registers_per_sm": self.max_registers_per_sm,
            "max_shared_memory_bytes": self.max_shared_memory_bytes,
            "supports_wmma": self.supports_wmma,
            "supports_fp8": self.supports_fp8,
            "supports_fp8_mma": self.supports_fp8_mma,
            "supports_async_copy": self.supports_async_copy,
            "supports_cooperative_grid": self.supports_cooperative_grid,
            "supports_tma": self.supports_tma,
            "supports_warp_specialize": self.supports_warp_specialize,
            "supports_grid_sync": self.supports_grid_sync,
            "supports_mma_v3": self.supports_mma_v3,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "HcuCapability":
        if data.get("schema") != "flagmega.hcu-capability/v0":
            raise IRSchemaError(f"Unsupported HCU capability schema {data.get('schema')!r}.")
        return cls(
            arch=str(data["arch"]),
            warp_size=int(data["warp_size"]),
            max_threads_per_block=int(data["max_threads_per_block"]),
            max_threads_per_sm=int(data["max_threads_per_sm"]),
            max_registers_per_sm=int(data["max_registers_per_sm"]),
            max_shared_memory_bytes=int(data["max_shared_memory_bytes"]),
            supports_wmma=bool(data["supports_wmma"]),
            supports_fp8=bool(data["supports_fp8"]),
            supports_fp8_mma=bool(data["supports_fp8_mma"]),
            supports_async_copy=bool(data["supports_async_copy"]),
            supports_cooperative_grid=bool(data["supports_cooperative_grid"]),
            supports_tma=bool(data["supports_tma"]),
            supports_warp_specialize=bool(data["supports_warp_specialize"]),
            supports_grid_sync=bool(data["supports_grid_sync"]),
            supports_mma_v3=bool(data["supports_mma_v3"]),
        )


__all__ = ["HcuCapability"]
