# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch geometry over an already fixed data distribution.

A launch geometry changes how one kernel program executes, never which
values it owns. It is applied by the TIR lowering after the distribution
search has fixed every SBP and mesh choice, so selecting a variant can
never silently reshard a tensor. Implementations may declare the exact
warp counts and register budgets their renderer accepts; those become
target-proven candidates. A candidate authored later at the checkpoint is
accepted structurally and must prove itself through the numerical gate and
artifact verification; lowering still enforces the base candidate's
minimum warps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import cast

from flagmega.errors import IRSchemaError
from flagmega.ir.execution_mesh import KernelProgramKind
from flagmega.ir.launch_recipe import TASK_LAUNCH_SCHEMA, TaskLaunchRecipe

LAUNCH_GEOMETRY_SCHEMA = "flagmega.launch-geometry/v1"
_SUPPORTED_WARP_COUNTS = frozenset((1, 2, 4, 8, 16, 32))
_GEOMETRY_FIELDS = frozenset(
    ("schema", "num_warps", "maxnreg", "task_mapping", "base_candidate"))


@dataclass(frozen=True)
class LaunchGeometry:
    """One reviewed execution geometry for a selected kernel candidate.

    ``num_warps`` and ``maxnreg`` are exact overrides. ``task_mapping`` may
    only refine the base independent-task schema by changing ``max_ctas``:
    the task domain, tile size, program kind, and resident-CTA count stay
    the implementation's contract. ``base_candidate`` binds the geometry to
    the TIR candidate it was proposed for so a later candidate change fails
    loudly instead of applying an incompatible launch.
    """

    num_warps: int | None = None
    maxnreg: int | None = None
    task_mapping: Mapping[str, object] | None = None
    base_candidate: str | None = None
    _schema: str = field(default=LAUNCH_GEOMETRY_SCHEMA, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.num_warps is None and self.maxnreg is None and self.task_mapping is None:
            raise IRSchemaError("Launch geometry must change at least one launch knob.")
        if self.num_warps is not None and (
                type(self.num_warps) is not int or self.num_warps not in _SUPPORTED_WARP_COUNTS):
            raise IRSchemaError("Launch geometry num_warps must be a power of two in [1, 32].")
        if self.maxnreg is not None and (
                type(self.maxnreg) is not int or self.maxnreg < 8 or self.maxnreg > 256
                or self.maxnreg % 8):
            raise IRSchemaError("Launch geometry maxnreg must be a multiple of eight in [8, 256].")
        if self.base_candidate is not None and (
                not isinstance(self.base_candidate, str) or not self.base_candidate.strip()):
            raise IRSchemaError("Launch geometry base_candidate must be a non-empty string.")
        if self.task_mapping is not None:
            if not isinstance(self.task_mapping, Mapping):
                raise IRSchemaError("Launch geometry task_mapping must be a mapping.")
            mapping = dict(self.task_mapping)
            compact_fields = {"schema", "program_kind", "max_ctas", "ctas_per_sm"}
            if mapping.get("schema") == TASK_LAUNCH_SCHEMA and set(mapping) == compact_fields:
                # The compact independent-task mapping is expanded against the
                # node's vector schedule when the kernel is rendered; here it
                # must already carry the persistent CTA cap that will change.
                try:
                    recipe = TaskLaunchRecipe(
                        1, 1, cast(KernelProgramKind, mapping["program_kind"]),
                        cast("int | None", mapping["max_ctas"]),
                        cast(int, mapping["ctas_per_sm"]))
                except (IRSchemaError, KeyError, TypeError, ValueError) as error:
                    raise IRSchemaError(
                        "Launch geometry compact task mapping is not a task launch recipe.") from error
            else:
                try:
                    recipe = TaskLaunchRecipe.from_data(mapping)
                except (IRSchemaError, KeyError, TypeError, ValueError) as error:
                    raise IRSchemaError(
                        "Launch geometry task_mapping is not a task launch recipe.") from error
            if type(recipe) is not TaskLaunchRecipe:
                raise IRSchemaError(
                    "Launch geometry only refines the base independent-task mapping.")
            if recipe.max_ctas is None:
                raise IRSchemaError(
                    "Launch geometry task_mapping must set max_ctas; the uncapped mapping is the default.")
            object.__setattr__(self, "task_mapping", MappingProxyType(mapping))

    @property
    def variant(self) -> str:
        """Stable candidate suffix for this geometry."""
        parts = []
        if self.num_warps is not None:
            parts.append(f"warps-{self.num_warps}")
        if self.maxnreg is not None:
            parts.append(f"maxnreg-{self.maxnreg}")
        if self.task_mapping is not None:
            parts.append(f"ctas-{self.task_mapping['max_ctas']}")
        return "-".join(parts)

    def candidate_id(self, base_candidate: str) -> str:
        return f"{base_candidate}.{self.variant}"

    def to_data(self) -> dict[str, object]:
        return {
            "schema": LAUNCH_GEOMETRY_SCHEMA,
            "num_warps": self.num_warps,
            "maxnreg": self.maxnreg,
            "task_mapping": None if self.task_mapping is None else dict(self.task_mapping),
            "base_candidate": self.base_candidate,
        }

    @classmethod
    def from_data(cls, data) -> LaunchGeometry:
        if not isinstance(data, Mapping) or set(data) != _GEOMETRY_FIELDS:
            raise IRSchemaError("Launch geometry has unknown or missing fields.")
        if data.get("schema") != LAUNCH_GEOMETRY_SCHEMA:
            raise IRSchemaError("Unsupported launch geometry schema.")
        return cls(
            data.get("num_warps"),
            data.get("maxnreg"),
            data.get("task_mapping"),
            data.get("base_candidate"),
        )


__all__ = ["LAUNCH_GEOMETRY_SCHEMA", "LaunchGeometry"]
