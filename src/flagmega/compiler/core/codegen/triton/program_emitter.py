# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit launches from explicitly scheduled ExecutionProgram/v3 entries."""

from __future__ import annotations

import keyword
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from flagmega.contracts.hardware_model import HardwareModel

EXECUTION_PROGRAM_SCHEMA = "ExecutionProgram/v3"
LaunchMode = Literal["sequential", "pdl_chained", "persistent_megakernel"]


def _identifier(value: str) -> bool:
    return value.isidentifier() and not keyword.iskeyword(value)


@dataclass(frozen=True)
class GridAxis:
    """Ceiling division of an integer extent or a scalar entry argument."""

    extent: int | str
    tile: int = 1

    def __post_init__(self):
        if type(self.tile) is not int or self.tile < 1:
            raise ValueError("Grid tiles must be positive integers.")
        if type(self.extent) is int and self.extent >= 0:
            return
        if not isinstance(self.extent, str) or not _identifier(self.extent):
            raise ValueError("Grid extent must be a nonnegative integer or scalar argument.")

    def source(self) -> str:
        return str(self.extent) if self.tile == 1 else f"(({self.extent} + {self.tile - 1}) // {self.tile})"

    def to_data(self) -> dict:
        return {"extent": self.extent, "tile": self.tile}


@dataclass(frozen=True)
class KernelLaunch:
    kernel: str
    arguments: tuple[str, ...]
    grid: tuple[GridAxis, ...]
    num_warps: int = 1
    num_stages: int = 1
    waits_for_predecessor: bool = False
    releases_successor: bool = False
    persistent: bool = False
    enable_fp_fusion: bool | None = None

    def __post_init__(self):
        if not all(_identifier(name) for name in (self.kernel, *self.arguments)):
            raise ValueError("Kernel and argument names must be Python identifiers.")
        if not 1 <= len(self.grid) <= 3 or not all(isinstance(axis, GridAxis) for axis in self.grid):
            raise ValueError("A launch requires one to three grid axes.")
        if any(type(value) is not int or value < 1 for value in (self.num_warps, self.num_stages)):
            raise ValueError("Launch warps and stages must be positive integers.")

    def to_data(self) -> dict:
        return {
            "kernel": self.kernel, "arguments": list(self.arguments), "grid": [axis.to_data() for axis in self.grid],
            "num_warps": self.num_warps, "num_stages": self.num_stages,
            "waits_for_predecessor": self.waits_for_predecessor, "releases_successor": self.releases_successor,
            "persistent": self.persistent, "enable_fp_fusion": self.enable_fp_fusion,
        }


@dataclass(frozen=True)
class ExecutionProgram:
    mode: LaunchMode
    arguments: tuple[str, ...]
    launches: tuple[KernelLaunch, ...]
    token_bounds: tuple[int, int] | None = None

    def __post_init__(self):
        if self.mode not in {"sequential", "pdl_chained", "persistent_megakernel"}:
            raise ValueError(f"Unsupported execution mode {self.mode!r}.")
        if (not self.launches or not all(_identifier(name) for name in self.arguments)
                or len(self.arguments) != len(set(self.arguments))):
            raise ValueError("An execution program requires launches and distinct argument names.")
        symbols = {launch.kernel for launch in self.launches}
        if symbols & set(self.arguments):
            raise ValueError("Kernel symbols cannot be shadowed by entry arguments.")
        for i, launch in enumerate(self.launches):
            referenced = set(launch.arguments) | {axis.extent for axis in launch.grid if isinstance(axis.extent, str)}
            if referenced.difference(self.arguments):
                raise ValueError("Launch references an unbound entry argument.")
            chained = self.mode == "pdl_chained"
            if (launch.waits_for_predecessor != (chained and i > 0)
                    or launch.releases_successor != (chained and i < len(self.launches) - 1)):
                raise ValueError("PDL launch boundaries must pair releases with successor waits.")
            if launch.persistent != (self.mode == "persistent_megakernel"):
                raise ValueError("The launch and program persistence flags must agree.")
        if self.mode == "pdl_chained" and len(self.launches) < 2:
            raise ValueError("A dependent launch chain needs at least two launches.")
        if self.mode == "persistent_megakernel" and (len(self.launches) != 1 or self.token_bounds != (1, 1)):
            raise ValueError("A persistent megakernel must be explicitly synthesized for the single-token bucket.")

    def to_data(self) -> dict:
        return {
            "schema": EXECUTION_PROGRAM_SCHEMA, "mode": self.mode, "arguments": list(self.arguments),
            "launches": [launch.to_data() for launch in self.launches],
            "token_bounds": list(self.token_bounds) if self.token_bounds is not None else None,
        }

    @classmethod
    def from_data(cls, data: Mapping) -> ExecutionProgram:
        if data.get("schema") != EXECUTION_PROGRAM_SCHEMA:
            raise ValueError("Expected ExecutionProgram/v3.")
        launches = tuple(KernelLaunch(**{
            **launch, "arguments": tuple(launch["arguments"]),
            "grid": tuple(GridAxis(**axis) for axis in launch["grid"]),
        }) for launch in data["launches"])
        bounds = data.get("token_bounds")
        return cls(data["mode"], tuple(data["arguments"]), launches, None if bounds is None else tuple(bounds))


def emit_program(program: ExecutionProgram, hardware: HardwareModel, *, name: str = "launch") -> str:
    """Produce a Python launcher over existing kernel symbols and actual launch geometry."""
    occupied = set(program.arguments) | {launch.kernel for launch in program.launches}
    if not _identifier(name) or name in occupied:
        raise ValueError("Invalid or occupied launch function name.")
    if program.mode == "pdl_chained" and not hardware.supports("pdl"):
        raise ValueError(f"{hardware.target_name} does not support dependent launches.")
    if program.mode == "persistent_megakernel" and not hardware.supports("cooperative_grid"):
        raise ValueError(f"{hardware.target_name} does not support cooperative launches.")
    lines = [f"def {name}({', '.join(program.arguments)}):"]
    for launch in program.launches:
        extents = tuple(axis.source() for axis in launch.grid)
        grid = f"({', '.join(extents)}{',' if len(extents) == 1 else ''})"
        options = [f"num_warps={launch.num_warps}", f"num_stages={launch.num_stages}"]
        if program.mode == "pdl_chained" and launch.waits_for_predecessor:
            options.append("launch_pdl=True")
        if launch.enable_fp_fusion is not None:
            options.append(f"enable_fp_fusion={launch.enable_fp_fusion}")
        if launch.persistent:
            options.append("launch_cooperative_grid=True")
        args = ", ".join((*launch.arguments, *options))
        if any(isinstance(axis.extent, str) for axis in launch.grid):
            condition = " and ".join(f"{axis.extent} > 0" for axis in launch.grid)
            if program.mode != "sequential":
                raise ValueError("Dependent and persistent entries require nonempty static grids.")
            lines.extend((f"    if {condition}:", f"        {launch.kernel}[{grid}]({args})"))
        elif all(axis.extent for axis in launch.grid):
            lines.append(f"    {launch.kernel}[{grid}]({args})")
        elif program.mode != "sequential":
            raise ValueError("Dependent and persistent entries require nonempty grids.")
    if len(lines) == 1:
        lines.append("    pass")
    return "\n".join(lines) + "\n"
