# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative hardware fusion policies and override rules (TOML / JSON)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagmega.contracts.hardware_model import HardwareModel

FUSION_TUNING_SCHEMA = "flagmega.fusion-tuning/v1"
FUSION_TUNING_FILE_ENV = "FLAGMEGA_FUSION_TUNING_FILE"

DEFAULT_FUSION_PATTERNS = frozenset({
    "matmul_epilogue", "conv_epilogue", "norm_quant", "norm_epilogue", "elementwise_chain",
})
ALL_FUSION_PATTERNS = DEFAULT_FUSION_PATTERNS | frozenset({
    "norm_rope", "residual_norm", "routed_moe_mlp", "residual_stream_mix", "attention_epilogue",
})
FUSION_ACTIONS = frozenset({"allow", "forbid", "prefer"})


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


def _optional_int(raw: Any, field: str, *, minimum: int = 1) -> int | None:
    if raw is None:
        return None
    if type(raw) is not int or raw < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum} or None, got {raw!r}.")
    return raw


def _optional_nonnegative_float(raw: Any, field: str) -> float | None:
    if raw is None:
        return None
    if type(raw) not in (int, float) or not math.isfinite(raw) or raw < 0:
        raise ValueError(f"{field} must be a finite non-negative number or None, got {raw!r}.")
    return float(raw)


def _toml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_scalar(item) for item in value) + "]"
    raise ValueError(f"Unsupported TOML value {value!r}.")


@dataclass(frozen=True)
class FusionRule:
    """One declarative fusion override matched against target, pattern, and shape."""

    pattern: str
    action: str = "allow"
    target: str | None = None
    dtype: str | None = None
    weight_encoding: str | None = None
    m_range: tuple[int, int] | None = None
    n_range: tuple[int, int] | None = None
    ops_range: tuple[int, int] | None = None
    min_savings_bytes: int | None = None
    min_benefit_us: float | None = None
    max_region_ops: int | None = None
    max_live_intermediates: int | None = None
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.pattern not in ALL_FUSION_PATTERNS:
            raise ValueError(
                f"Unknown fusion pattern {self.pattern!r}; expected one of {sorted(ALL_FUSION_PATTERNS)}."
            )
        if self.action not in FUSION_ACTIONS:
            raise ValueError(f"Unknown fusion action {self.action!r}; expected one of {sorted(FUSION_ACTIONS)}.")
        _optional_int(self.min_savings_bytes, "min_savings_bytes", minimum=0)
        _optional_nonnegative_float(self.min_benefit_us, "min_benefit_us")
        _optional_int(self.max_region_ops, "max_region_ops", minimum=2)
        _optional_int(self.max_live_intermediates, "max_live_intermediates", minimum=1)

    def matches(
        self,
        target_name: str | None,
        *,
        pattern: str,
        dtype: str | None = None,
        weight_encoding: str | None = None,
        m: int = 1,
        n: int = 1,
        ops: int = 2,
    ) -> bool:
        return (
            self.pattern == pattern
            and (self.target is None or self.target == target_name)
            and (self.dtype is None or self.dtype == dtype)
            and (self.weight_encoding is None or self.weight_encoding == weight_encoding)
            and _in_range(m, self.m_range)
            and _in_range(n, self.n_range)
            and _in_range(ops, self.ops_range)
        )

    def specificity(self) -> tuple[int, int]:
        exact_fields = sum(field is not None for field in (self.target, self.dtype, self.weight_encoding))
        range_fields = sum(bounds is not None for bounds in (self.m_range, self.n_range, self.ops_range))
        exact_bounds = sum(bounds is not None and bounds[0] == bounds[1]
                           for bounds in (self.m_range, self.n_range, self.ops_range))
        return (exact_fields * 4 + range_fields * 2 + exact_bounds, exact_bounds)

    def to_data(self) -> dict[str, Any]:
        data: dict[str, Any] = {"pattern": self.pattern, "action": self.action}
        for key in ("target", "dtype", "weight_encoding", "min_savings_bytes", "min_benefit_us",
                    "max_region_ops", "max_live_intermediates"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        for key in ("m_range", "n_range", "ops_range"):
            bounds = getattr(self, key)
            if bounds is not None:
                data[key] = list(bounds)
        if self.rationale:
            data["rationale"] = self.rationale
        return data

    def to_toml_block(self, *, table_name: str = "rules", omit_target: bool = False) -> str:
        data = self.to_data()
        if omit_target:
            data.pop("target", None)
        order = (
            "target", "pattern", "action", "dtype", "weight_encoding",
            "m_range", "n_range", "ops_range",
            "min_savings_bytes", "min_benefit_us", "max_region_ops", "max_live_intermediates",
            "rationale",
        )
        lines = [f"[[{table_name}]]"]
        for key in order:
            if key in data:
                lines.append(f"{key} = {_toml_scalar(data[key])}")
        return "\n".join(lines) + "\n"

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> FusionRule:
        if not isinstance(data, Mapping):
            raise ValueError("Each fusion tuning rule must be a mapping.")
        pattern = _optional_str(data.get("pattern"), "pattern")
        if pattern is None:
            raise ValueError("Fusion tuning rule requires 'pattern'.")
        return cls(
            pattern=pattern,
            action=str(data.get("action", "allow")),
            target=_optional_str(data.get("target"), "target"),
            dtype=_optional_str(data.get("dtype"), "dtype"),
            weight_encoding=_optional_str(data.get("weight_encoding"), "weight_encoding"),
            m_range=_parse_range(data.get("m_range"), "m_range"),
            n_range=_parse_range(data.get("n_range"), "n_range"),
            ops_range=_parse_range(data.get("ops_range"), "ops_range"),
            min_savings_bytes=_optional_int(data.get("min_savings_bytes"), "min_savings_bytes", minimum=0),
            min_benefit_us=_optional_nonnegative_float(data.get("min_benefit_us"), "min_benefit_us"),
            max_region_ops=_optional_int(data.get("max_region_ops"), "max_region_ops", minimum=2),
            max_live_intermediates=_optional_int(
                data.get("max_live_intermediates"), "max_live_intermediates", minimum=1,
            ),
            rationale=str(data.get("rationale", "")),
        )


@dataclass(frozen=True)
class FusionProfile:
    """Target-level fusion configuration declared in targets/<vendor>/<arch>.toml."""

    enabled_patterns: frozenset[str] = DEFAULT_FUSION_PATTERNS
    minimum_savings_bytes: int = 1
    minimum_benefit_us: float = 0.0
    max_region_ops: int | None = None
    max_live_intermediates: int | None = None
    max_sram_fraction: float = 0.75
    rules: tuple[FusionRule, ...] = ()

    def __post_init__(self) -> None:
        patterns = frozenset(self.enabled_patterns)
        if not patterns <= ALL_FUSION_PATTERNS:
            unknown = sorted(patterns - ALL_FUSION_PATTERNS)
            raise ValueError(f"Unknown fusion pattern(s): {', '.join(unknown)}.")
        object.__setattr__(self, "enabled_patterns", patterns)
        object.__setattr__(self, "rules", tuple(self.rules))
        if type(self.minimum_savings_bytes) is not int or self.minimum_savings_bytes < 0:
            raise ValueError("minimum_savings_bytes must be a non-negative integer.")
        if (type(self.minimum_benefit_us) not in (int, float)
                or not math.isfinite(self.minimum_benefit_us) or self.minimum_benefit_us < 0):
            raise ValueError("minimum_benefit_us must be a finite non-negative number.")
        _optional_int(self.max_region_ops, "max_region_ops", minimum=2)
        _optional_int(self.max_live_intermediates, "max_live_intermediates", minimum=1)
        if (type(self.max_sram_fraction) not in (int, float)
                or not math.isfinite(self.max_sram_fraction) or not 0 < self.max_sram_fraction <= 1.0):
            raise ValueError("max_sram_fraction must be in (0, 1].")


@dataclass(frozen=True)
class FusionTuningTable:
    """Immutable collection of declarative fusion override rules."""

    rules: tuple[FusionRule, ...] = ()
    schema: str = FUSION_TUNING_SCHEMA

    def lookup(
        self,
        target_name: str | None,
        *,
        pattern: str,
        dtype: str | None = None,
        weight_encoding: str | None = None,
        m: int = 1,
        n: int = 1,
        ops: int = 2,
    ) -> tuple[FusionRule, ...]:
        if not self.rules:
            return ()
        matched = [
            (rule.specificity(), -index, rule)
            for index, rule in enumerate(self.rules)
            if rule.matches(
                target_name, pattern=pattern, dtype=dtype, weight_encoding=weight_encoding, m=m, n=n, ops=ops,
            )
        ]
        matched.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return tuple(item[2] for item in matched)

    def to_data(self) -> dict[str, Any]:
        return {"schema": self.schema, "rules": [rule.to_data() for rule in self.rules]}

    def to_toml(self) -> str:
        header = f"schema = {json.dumps(self.schema)}\n"
        blocks = [rule.to_toml_block(table_name="rules") for rule in self.rules]
        return header + ("\n" + "\n".join(blocks) if blocks else "")

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> FusionTuningTable:
        if not isinstance(data, Mapping):
            raise ValueError("Fusion tuning document must be a mapping.")
        schema = data.get("schema", FUSION_TUNING_SCHEMA)
        if schema != FUSION_TUNING_SCHEMA:
            raise ValueError(f"Unsupported fusion tuning schema {schema!r}; expected {FUSION_TUNING_SCHEMA!r}.")
        raw_rules = data.get("rules", ())
        if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)):
            raise ValueError("Fusion tuning 'rules' must be a list.")
        return cls(rules=tuple(FusionRule.from_data(item) for item in raw_rules), schema=schema)

    @classmethod
    def load(cls, path: str | Path) -> FusionTuningTable:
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
            raise ValueError(f"Unsupported fusion tuning extension {file.suffix!r}; use .toml or .json.")
        return cls.from_data(data)


@cache
def _load_cached_fusion_table(path: str) -> FusionTuningTable:
    return FusionTuningTable.load(path)


def default_fusion_tuning_table() -> FusionTuningTable:
    """Return the fusion tuning table configured via FLAGMEGA_FUSION_TUNING_FILE, or an empty table."""
    configured = os.environ.get(FUSION_TUNING_FILE_ENV, "").strip()
    if not configured:
        return FusionTuningTable()
    return _load_cached_fusion_table(configured)


def validate_fusion_rule(hardware: HardwareModel, rule: object) -> str | None:
    """Validate that a ``FusionRule`` is compatible with ``hardware``."""
    if not isinstance(rule, FusionRule):
        return f"Expected FusionRule, got {type(rule).__name__}."
    if rule.target is not None and rule.target != hardware.target_name:
        return f"Fusion rule target {rule.target!r} does not match hardware {hardware.target_name!r}."
    if rule.weight_encoding is not None and rule.weight_encoding not in hardware.quant_encodings:
        return f"Unsupported quantization encoding {rule.weight_encoding!r} for {hardware.target_name}."
    return None


def validate_fusion_profile(hardware: HardwareModel) -> list[str]:
    """Validate the target's ``FusionProfile`` and all bundled ``[[fusion_rules]]``."""
    errors: list[str] = []
    for index, rule in enumerate(hardware.fusion.rules):
        reason = validate_fusion_rule(hardware, rule)
        if reason is not None:
            errors.append(f"fusion_rules[{index}] ({rule.pattern}): {reason}")
    return errors
