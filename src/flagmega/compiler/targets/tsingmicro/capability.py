# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical capabilities of one TsingMicro TX81 device.

Limits follow the FlagTree ``tsingmicro`` Triton backend for TX81:

- ``GPUTarget("txda", capability=1, warp_size=16)``
- ``max_shared_mem = 3 MiB - 64 KiB - 64 KiB``
- ``n_max_threads = 1024`` and ``n_regs = 256`` from ``loadBinary``
- ``multiprocessor_count`` reports the TX81 physical tile count (16 for the 4x4 tile chip)

NVIDIA TMA, WGMMA ``mma_v3``, and warp specialization stay off: TXDAOptions
defaults ``enable_warp_specialization=False``, and the TLE whitelist has no
CUDA TMA/WGMMA primitives. Cooperative grid and grid-wide sync stay off
because the TX81 HAL rejects the GPU grid-wide barrier ABI.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar

from flagmega.errors import IRSchemaError

# FlagTree tsingmicro driver.py / driver.cpp shared-memory formula.
_SHARED_MEMORY_BYTES = 1024 * 1024 * 3 - 0x10000 - 0x10000
# loadBinary reports n_regs=256; n_max_threads=1024.
_REGISTERS_PER_THREAD = 256
_MAX_THREADS = 1024


@dataclass(frozen=True)
class TsingmicroTx81Capability:
    """Physical capabilities of one TsingMicro TX81 device."""

    schema: ClassVar[str] = "flagmega.tsingmicro-tx81-capability/v1"
    package_profile: ClassVar[str] = "tsingmicro_tx81"

    compute_capability: tuple[int, int] = (1, 0)
    warp_size: int = 16
    max_threads_per_block: int = _MAX_THREADS
    max_threads_per_sm: int = _MAX_THREADS
    max_registers_per_sm: int = _REGISTERS_PER_THREAD * _MAX_THREADS
    max_shared_memory_bytes: int = _SHARED_MEMORY_BYTES
    # TX81 is a 4x4 tile chip (16 tiles); one persistent program per tile.
    tile_count: int = 16
    pool_function_arguments: bool = False
    typed_pool_views: bool = True
    force_logical_packing: bool = True
    local_tile_barriers: bool = True
    persistent_grid_uses_tiles: bool = True
    tile_grid_stride: bool = True
    supports_cooperative_decode: bool = False
    elides_active_masks: bool = True
    affine_vector_weight_tile: bool = True
    supports_fp8: bool = False
    supports_fp8_mma: bool = False
    supports_async_copy: bool = False
    supports_cooperative_grid: bool = False
    supports_tma: bool = False
    supports_warp_specialize: bool = False
    supports_grid_sync: bool = False
    supports_mma_v3: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_capability", tuple(self.compute_capability))
        if self.compute_capability != (1, 0):
            raise IRSchemaError("TsingmicroTx81Capability requires compute capability (1, 0).")
        for name in (
            "warp_size",
            "max_threads_per_block",
            "max_threads_per_sm",
            "max_registers_per_sm",
            "max_shared_memory_bytes",
            "tile_count",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise IRSchemaError(f"TsingmicroTx81Capability {name} must be positive.")
        if self.warp_size != 16:
            raise IRSchemaError("TsingmicroTx81Capability requires warp_size 16.")
        if self.max_threads_per_block > self.max_threads_per_sm:
            raise IRSchemaError(
                "TX81 max_threads_per_block cannot exceed max_threads_per_sm."
            )
        for name in (
            "pool_function_arguments",
            "typed_pool_views",
            "force_logical_packing",
            "local_tile_barriers",
            "persistent_grid_uses_tiles",
            "tile_grid_stride",
            "supports_cooperative_decode",
            "elides_active_masks",
            "affine_vector_weight_tile",
            "supports_fp8",
            "supports_fp8_mma",
            "supports_async_copy",
            "supports_cooperative_grid",
            "supports_tma",
            "supports_warp_specialize",
            "supports_grid_sync",
            "supports_mma_v3",
        ):
            if type(getattr(self, name)) is not bool:
                raise IRSchemaError(f"TsingmicroTx81Capability {name} must be bool.")

    @property
    def features(self) -> frozenset[str]:
        values = {"fp8"} if self.supports_fp8 else set()
        for enabled, name in (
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
        return tuple(sorted({str(value) for value in requirements} - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "compute_capability": list(self.compute_capability),
            "warp_size": self.warp_size,
            "max_threads_per_block": self.max_threads_per_block,
            "max_threads_per_sm": self.max_threads_per_sm,
            "max_registers_per_sm": self.max_registers_per_sm,
            "max_shared_memory_bytes": self.max_shared_memory_bytes,
            "tile_count": self.tile_count,
            "pool_function_arguments": self.pool_function_arguments,
            "typed_pool_views": self.typed_pool_views,
            "force_logical_packing": self.force_logical_packing,
            "local_tile_barriers": self.local_tile_barriers,
            "persistent_grid_uses_tiles": self.persistent_grid_uses_tiles,
            "tile_grid_stride": self.tile_grid_stride,
            "supports_cooperative_decode": self.supports_cooperative_decode,
            "elides_active_masks": self.elides_active_masks,
            "affine_vector_weight_tile": self.affine_vector_weight_tile,
            "supports_fp8": self.supports_fp8,
            "supports_fp8_mma": self.supports_fp8_mma,
            "supports_async_copy": self.supports_async_copy,
            "supports_cooperative_grid": self.supports_cooperative_grid,
            "supports_tma": self.supports_tma,
            "supports_warp_specialize": self.supports_warp_specialize,
            "supports_grid_sync": self.supports_grid_sync,
            "supports_mma_v3": self.supports_mma_v3,
        }

    def to_snapshot(self) -> dict[str, object]:
        return self.to_data()

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> TsingmicroTx81Capability:
        if data.get("schema") != cls.schema:
            raise IRSchemaError(
                f"Unsupported TX81 capability schema {data.get('schema')!r}."
            )
        return cls(
            compute_capability=tuple(data["compute_capability"]),
            warp_size=data["warp_size"],
            max_threads_per_block=data["max_threads_per_block"],
            max_threads_per_sm=data["max_threads_per_sm"],
            max_registers_per_sm=data["max_registers_per_sm"],
            max_shared_memory_bytes=data["max_shared_memory_bytes"],
            tile_count=data.get("tile_count", 1),
            pool_function_arguments=data.get("pool_function_arguments", False),
            typed_pool_views=data.get("typed_pool_views", True),
            force_logical_packing=data.get("force_logical_packing", True),
            local_tile_barriers=data.get("local_tile_barriers", True),
            persistent_grid_uses_tiles=data.get("persistent_grid_uses_tiles", True),
            tile_grid_stride=data.get("tile_grid_stride", True),
            supports_cooperative_decode=data.get("supports_cooperative_decode", False),
            elides_active_masks=data.get("elides_active_masks", True),
            affine_vector_weight_tile=data.get("affine_vector_weight_tile", True),
            supports_fp8=data["supports_fp8"],
            supports_fp8_mma=data["supports_fp8_mma"],
            supports_async_copy=data["supports_async_copy"],
            supports_cooperative_grid=data["supports_cooperative_grid"],
            supports_tma=data["supports_tma"],
            supports_warp_specialize=data["supports_warp_specialize"],
            supports_grid_sync=data["supports_grid_sync"],
            supports_mma_v3=data["supports_mma_v3"],
        )
