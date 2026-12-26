# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Data-driven schedule tuning override tables (JSON / TOML) for ScheduleSolver."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagmega.contracts.schedule_solver import ScheduleCandidate, ScheduleProblem

SCHEDULE_TUNING_SCHEMA = "flagmega.schedule-tuning/v1"
TUNING_FILE_ENV = "FLAGMEGA_SCHEDULE_TUNING_FILE"


def _parse_range(raw: Any, field: str) -> tuple[int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw < 1:
            raise ValueError(f"{field} must be a positive integer, got {raw!r}.")
        return (raw, raw)
    if (isinstance(raw, Sequence) and not isinstance(raw, (str, bytes))
            and len(raw) == 2 and all(type(v) is int and v >= 1 for v in raw) and raw[0] <= raw[1]):
        return (raw[0], raw[1])
    raise ValueError(f"{field} must be a positive int or [min, max] pair, got {raw!r}.")


def _in_range(value: int, bounds: tuple[int, int] | None) -> bool:
    return bounds is None or bounds[0] <= value <= bounds[1]


def _optional_str(raw: Any, field: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{field} must be a nonempty string or None, got {raw!r}.")
    return raw


@dataclass(frozen=True)
class ScheduleTuningRule:
    """One declarative schedule override matched against target name and problem shape."""

    candidate: ScheduleCandidate
    target: str | None = None
    op_kind: str | None = None
    dtype: str | None = None
    weight_encoding: str | None = None
    activation_encoding: str | None = None
    fusion_role: str | None = None
    m_range: tuple[int, int] | None = None
    n_range: tuple[int, int] | None = None
    k_range: tuple[int, int] | None = None
    rationale: str = ""

    def matches(self, target_name: str, problem: ScheduleProblem) -> bool:
        m, n, k = problem.dimensions
        return (
            (self.target is None or self.target == target_name)
            and (self.op_kind is None or self.op_kind == problem.op_kind)
            and (self.dtype is None or self.dtype == problem.dtype.value)
            and (self.weight_encoding is None or self.weight_encoding == problem.weight_encoding)
            and (self.activation_encoding is None or self.activation_encoding == problem.activation_encoding)
            and (self.fusion_role is None or self.fusion_role == problem.fusion_role)
            and _in_range(m, self.m_range)
            and _in_range(n, self.n_range)
            and _in_range(k, self.k_range)
        )

    def specificity(self) -> tuple[int, int]:
        exact_fields = sum(
            field is not None for field in (
                self.target, self.op_kind, self.dtype, self.weight_encoding,
                self.activation_encoding, self.fusion_role,
            )
        )
        range_fields = sum(bounds is not None for bounds in (self.m_range, self.n_range, self.k_range))
        exact_bounds = sum(bounds is not None and bounds[0] == bounds[1]
                           for bounds in (self.m_range, self.n_range, self.k_range))
        return (exact_fields * 4 + range_fields * 2 + exact_bounds, exact_bounds)

    def to_data(self) -> dict[str, Any]:
        c = self.candidate
        data: dict[str, Any] = {
            "tile_m": c.tile_m, "tile_n": c.tile_n, "tile_k": c.tile_k,
            "split_k": c.split_k, "num_warps": c.num_warps, "num_stages": c.num_stages,
            "vector_width": c.vector_width, "use_pdl": c.use_pdl,
        }
        if c.layout_hint is not None:
            data["layout_hint"] = c.layout_hint
        for key in ("target", "op_kind", "dtype", "weight_encoding", "activation_encoding", "fusion_role"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        for key in ("m_range", "n_range", "k_range"):
            bounds = getattr(self, key)
            if bounds is not None:
                data[key] = list(bounds)
        if self.rationale:
            data["rationale"] = self.rationale
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> ScheduleTuningRule:
        from flagmega.contracts.schedule_solver import ScheduleCandidate

        if not isinstance(data, Mapping):
            raise ValueError("Each schedule tuning rule must be a mapping.")
        candidate = ScheduleCandidate(
            tile_m=int(data["tile_m"]),
            tile_n=int(data["tile_n"]),
            tile_k=int(data["tile_k"]),
            split_k=int(data.get("split_k", 1)),
            num_warps=int(data.get("num_warps", 1)),
            num_stages=int(data.get("num_stages", 1)),
            vector_width=int(data.get("vector_width", 1)),
            use_pdl=bool(data.get("use_pdl", False)),
            layout_hint=_optional_str(data.get("layout_hint"), "layout_hint"),
        )
        return cls(
            candidate=candidate,
            target=_optional_str(data.get("target"), "target"),
            op_kind=_optional_str(data.get("op_kind"), "op_kind"),
            dtype=_optional_str(data.get("dtype"), "dtype"),
            weight_encoding=_optional_str(data.get("weight_encoding"), "weight_encoding"),
            activation_encoding=_optional_str(data.get("activation_encoding"), "activation_encoding"),
            fusion_role=_optional_str(data.get("fusion_role"), "fusion_role"),
            m_range=_parse_range(data.get("m_range"), "m_range"),
            n_range=_parse_range(data.get("n_range"), "n_range"),
            k_range=_parse_range(data.get("k_range"), "k_range"),
            rationale=str(data.get("rationale", "")),
        )


@dataclass(frozen=True)
class ScheduleTuningTable:
    """Immutable collection of declarative schedule override rules."""

    rules: tuple[ScheduleTuningRule, ...] = ()
    schema: str = SCHEDULE_TUNING_SCHEMA

    def lookup(self, target_name: str, problem: ScheduleProblem) -> tuple[ScheduleCandidate, ...]:
        if not self.rules:
            return ()
        matched = [
            (rule.specificity(), -index, rule.candidate)
            for index, rule in enumerate(self.rules)
            if rule.matches(target_name, problem)
        ]
        matched.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return tuple(item[2] for item in matched)

    def to_data(self) -> dict[str, Any]:
        return {"schema": self.schema, "rules": [rule.to_data() for rule in self.rules]}

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> ScheduleTuningTable:
        if not isinstance(data, Mapping):
            raise ValueError("Schedule tuning document must be a mapping.")
        schema = data.get("schema", SCHEDULE_TUNING_SCHEMA)
        if schema != SCHEDULE_TUNING_SCHEMA:
            raise ValueError(f"Unsupported schedule tuning schema {schema!r}; expected {SCHEDULE_TUNING_SCHEMA!r}.")
        raw_rules = data.get("rules", ())
        if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)):
            raise ValueError("Schedule tuning 'rules' must be a list.")
        return cls(rules=tuple(ScheduleTuningRule.from_data(item) for item in raw_rules), schema=schema)

    @classmethod
    def load(cls, path: str | Path) -> ScheduleTuningTable:
        file = Path(path)
        text = file.read_text(encoding="utf-8")
        if file.suffix.lower() == ".toml":
            try:
                import tomllib
            except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
                import tomli as tomllib
            data = tomllib.loads(text)
        elif file.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            raise ValueError(f"Unsupported schedule tuning extension {file.suffix!r}; use .toml or .json.")
        return cls.from_data(data)


@cache
def _load_cached_table(path: str) -> ScheduleTuningTable:
    return ScheduleTuningTable.load(path)


def default_tuning_table() -> ScheduleTuningTable:
    """Return the tuning table configured via FLAGMEGA_SCHEDULE_TUNING_FILE, or an empty table."""
    configured = os.environ.get(TUNING_FILE_ENV, "").strip()
    if not configured:
        return ScheduleTuningTable()
    return _load_cached_table(configured)
