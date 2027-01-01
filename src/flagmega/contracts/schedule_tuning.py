# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Data-driven schedule tuning override tables (JSON / TOML) for ScheduleSolver."""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagmega.contracts.hardware_model import HardwareModel
    from flagmega.contracts.schedule_solver import ScheduleCandidate, ScheduleProblem

SCHEDULE_TUNING_SCHEMA = "flagmega.schedule-tuning/v1"
TUNING_FILE_ENV = "FLAGMEGA_SCHEDULE_TUNING_FILE"

# Whitelist of recognized extra_params keys and their allowed Python scalar types.
EXTRA_PARAM_SCHEMA: Mapping[str, tuple[type, ...]] = {
    "dp4a_schedule": (str,),
    "simt_k128_order": (bool,),
    "exact_div": (bool,),
    "packed_bytes_per_thread": (int,),
    "planar_q4_loop_stages": (int,),
    "dsm_budget_bytes": (int,),
    "quant_rows_per_cta": (int,),
    "quant_grid": (int,),
    "ctas_per_sm": (int,),
    "quant_groups_per_tile": (int,),
    "quant_num_warps": (int,),
    "quant_per_tensor_scale": (bool,),
    "n_tiles_per_cta": (int,),
    "num_splits": (int,),
    "group_m": (int,),
}


def _matches_expected_type(value: Any, allowed: tuple[type, ...]) -> bool:
    if isinstance(value, bool):
        return bool in allowed
    return any(isinstance(value, cls) and cls is not bool for cls in allowed)


def validate_rule_extra_params(rule: ScheduleTuningRule) -> tuple[str, ...]:
    """Check that every extra_params key is whitelisted with the expected scalar type."""
    errors: list[str] = []
    for key, value in rule.extra_params:
        allowed = EXTRA_PARAM_SCHEMA.get(key)
        if allowed is None:
            errors.append(
                f"unknown extra_params key {key!r} (allowed: {', '.join(sorted(EXTRA_PARAM_SCHEMA))})"
            )
        elif not _matches_expected_type(value, allowed):
            expected = "/".join(cls.__name__ for cls in allowed)
            errors.append(f"extra_params[{key!r}] expected {expected}, got {type(value).__name__}")
    return tuple(errors)


def _range_covers(outer: tuple[int, int] | None, inner: tuple[int, int] | None) -> bool:
    if outer is None:
        return True
    if inner is None:
        return False
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _rule_shadows(earlier: ScheduleTuningRule, later: ScheduleTuningRule) -> bool:
    """Return True if ``earlier`` completely dominates ``later`` for every lookup."""
    if earlier.variant != later.variant:
        return False
    if earlier.specificity() < later.specificity():
        return False
    for field in ("target", "op_kind", "dtype", "weight_encoding", "activation_encoding", "fusion_role"):
        e_val = getattr(earlier, field)
        l_val = getattr(later, field)
        if e_val is not None and e_val != l_val:
            return False
    for rfield in ("m_range", "n_range", "k_range", "nbytes_range", "elements_range"):
        if not _range_covers(getattr(earlier, rfield), getattr(later, rfield)):
            return False
    return True


def find_shadowed_rules(rules: Sequence[ScheduleTuningRule]) -> tuple[tuple[int, int], ...]:
    """Return ``(shadowed_index, shadowing_index)`` pairs for unreachable rules."""
    shadowed: list[tuple[int, int]] = []
    for later_idx in range(1, len(rules)):
        later = rules[later_idx]
        for earlier_idx in range(later_idx):
            if _rule_shadows(rules[earlier_idx], later):
                shadowed.append((later_idx, earlier_idx))
                break
    return tuple(shadowed)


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


def _optional_positive_int(raw: Any, field: str) -> int | None:
    if raw is None:
        return None
    if type(raw) is not int or raw < 1:
        raise ValueError(f"{field} must be a positive integer or None, got {raw!r}.")
    return raw


def _parse_extra_params(raw: Any) -> tuple[tuple[str, Any], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError("extra_params must be a mapping of primitive values.")
    items: list[tuple[str, Any]] = []
    for key, value in sorted(raw.items()):
        if not isinstance(key, str) or not key:
            raise ValueError("extra_params keys must be nonempty strings.")
        if not isinstance(value, (bool, int, float, str)):
            raise ValueError(f"extra_params[{key!r}] must be bool, int, float, or str, got {type(value).__name__}.")
        items.append((key, value))
    return tuple(items)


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
class ScheduleTuningRule:
    """One declarative schedule override matched against target name and problem shape."""

    candidate: ScheduleCandidate
    target: str | None = None
    op_kind: str | None = None
    dtype: str | None = None
    weight_encoding: str | None = None
    activation_encoding: str | None = None
    fusion_role: str | None = None
    variant: str | None = None
    m_range: tuple[int, int] | None = None
    n_range: tuple[int, int] | None = None
    k_range: tuple[int, int] | None = None
    nbytes_range: tuple[int, int] | None = None
    elements_range: tuple[int, int] | None = None
    extra_params: tuple[tuple[str, Any], ...] = ()
    rationale: str = ""

    def extra_param(self, key: str, default: Any = None) -> Any:
        for name, value in self.extra_params:
            if name == key:
                return value
        return default

    def matches(
        self,
        target_name: str,
        problem: ScheduleProblem,
        *,
        variant: str | None = None,
        allowed_variants: Collection[str] | None = None,
    ) -> bool:
        if variant is not None:
            if self.variant != variant:
                return False
        elif allowed_variants is not None:
            if self.variant is not None and self.variant not in allowed_variants:
                return False
        elif self.variant is not None:
            return False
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
            and _in_range(problem.effective_nbytes, self.nbytes_range)
            and _in_range(problem.effective_elements, self.elements_range)
        )

    def specificity(self) -> tuple[int, int]:
        exact_fields = sum(
            field is not None for field in (
                self.target, self.op_kind, self.dtype, self.weight_encoding,
                self.activation_encoding, self.fusion_role, self.variant,
            )
        )
        ranges = (self.m_range, self.n_range, self.k_range, self.nbytes_range, self.elements_range)
        range_fields = sum(bounds is not None for bounds in ranges)
        exact_bounds = sum(bounds is not None and bounds[0] == bounds[1] for bounds in ranges)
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
        if c.maxnreg is not None:
            data["maxnreg"] = c.maxnreg
        if c.cluster_size != 1:
            data["cluster_size"] = c.cluster_size
        if c.program_kind is not None:
            data["program_kind"] = c.program_kind
        if c.num_blocks is not None:
            data["num_blocks"] = c.num_blocks
        if c.ctas_per_sm is not None:
            data["ctas_per_sm"] = c.ctas_per_sm
        for key in ("target", "op_kind", "dtype", "weight_encoding", "activation_encoding", "fusion_role", "variant"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        for key in ("m_range", "n_range", "k_range", "nbytes_range", "elements_range"):
            bounds = getattr(self, key)
            if bounds is not None:
                data[key] = list(bounds)
        if self.extra_params:
            data["extra_params"] = dict(self.extra_params)
        if self.rationale:
            data["rationale"] = self.rationale
        return data

    def to_toml_block(self, *, table_name: str = "rules", omit_target: bool = False) -> str:
        data = self.to_data()
        if omit_target:
            data.pop("target", None)
        extras = data.pop("extra_params", None)
        order = (
            "target", "op_kind", "variant", "dtype", "weight_encoding", "activation_encoding", "fusion_role",
            "m_range", "n_range", "k_range", "nbytes_range", "elements_range",
            "tile_m", "tile_n", "tile_k", "split_k", "num_warps", "num_stages", "vector_width",
            "use_pdl", "layout_hint", "maxnreg", "cluster_size", "program_kind", "num_blocks", "ctas_per_sm",
            "rationale",
        )
        lines = [f"[[{table_name}]]"]
        for key in order:
            if key in data:
                lines.append(f"{key} = {_toml_scalar(data[key])}")
        if extras:
            pairs = ", ".join(f"{key} = {_toml_scalar(value)}" for key, value in sorted(extras.items()))
            lines.append(f"extra_params = {{ {pairs} }}")
        return "\n".join(lines) + "\n"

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
            maxnreg=_optional_positive_int(data.get("maxnreg"), "maxnreg"),
            cluster_size=int(data.get("cluster_size", 1)),
            program_kind=_optional_str(data.get("program_kind"), "program_kind"),
            num_blocks=_optional_positive_int(data.get("num_blocks"), "num_blocks"),
            ctas_per_sm=_optional_positive_int(data.get("ctas_per_sm"), "ctas_per_sm"),
        )
        return cls(
            candidate=candidate,
            target=_optional_str(data.get("target"), "target"),
            op_kind=_optional_str(data.get("op_kind"), "op_kind"),
            dtype=_optional_str(data.get("dtype"), "dtype"),
            weight_encoding=_optional_str(data.get("weight_encoding"), "weight_encoding"),
            activation_encoding=_optional_str(data.get("activation_encoding"), "activation_encoding"),
            fusion_role=_optional_str(data.get("fusion_role"), "fusion_role"),
            variant=_optional_str(data.get("variant"), "variant"),
            m_range=_parse_range(data.get("m_range"), "m_range"),
            n_range=_parse_range(data.get("n_range"), "n_range"),
            k_range=_parse_range(data.get("k_range"), "k_range"),
            nbytes_range=_parse_range(data.get("nbytes_range"), "nbytes_range"),
            elements_range=_parse_range(data.get("elements_range"), "elements_range"),
            extra_params=_parse_extra_params(data.get("extra_params")),
            rationale=str(data.get("rationale", "")),
        )


@dataclass(frozen=True)
class ScheduleTuningTable:
    """Immutable collection of declarative schedule override rules."""

    rules: tuple[ScheduleTuningRule, ...] = ()
    schema: str = SCHEDULE_TUNING_SCHEMA

    def lookup_rules(
        self,
        target_name: str,
        problem: ScheduleProblem,
        *,
        variant: str | None = None,
        allowed_variants: Collection[str] | None = None,
    ) -> tuple[ScheduleTuningRule, ...]:
        if not self.rules:
            return ()
        matched = [
            (rule.specificity(), -index, rule)
            for index, rule in enumerate(self.rules)
            if rule.matches(target_name, problem, variant=variant, allowed_variants=allowed_variants)
        ]
        matched.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return tuple(item[2] for item in matched)

    def lookup(
        self,
        target_name: str,
        problem: ScheduleProblem,
        *,
        variant: str | None = None,
        allowed_variants: Collection[str] | None = None,
    ) -> tuple[ScheduleCandidate, ...]:
        return tuple(
            rule.candidate
            for rule in self.lookup_rules(
                target_name, problem, variant=variant, allowed_variants=allowed_variants,
            )
        )

    def to_data(self) -> dict[str, Any]:
        return {"schema": self.schema, "rules": [rule.to_data() for rule in self.rules]}

    def to_toml(self) -> str:
        header = f'schema = {json.dumps(self.schema)}\n'
        blocks = [rule.to_toml_block(table_name="rules") for rule in self.rules]
        return header + ("\n" + "\n".join(blocks) if blocks else "")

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


_REGISTERED_RULES: dict[str, tuple[ScheduleTuningRule, ...]] = {}


def register_schedule_rules(target_name: str, rules: tuple[ScheduleTuningRule, ...]) -> None:
    """Register bundled target schedule rules loaded from a hardware profile."""
    if rules:
        _REGISTERED_RULES[target_name] = tuple(rules)
    else:
        _REGISTERED_RULES.pop(target_name, None)


def lookup_schedule_rule_with_source(
    hardware_or_target: HardwareModel | str | None,
    problem: ScheduleProblem,
    *,
    variant: str | None = None,
    allowed_variants: Collection[str] | None = None,
    tuning: ScheduleTuningTable | None = None,
    external_only: bool = False,
) -> tuple[ScheduleTuningRule | None, str | None]:
    """Return ``(rule, source)`` where ``source`` is ``'external'`` or ``'builtin'``.

    External tuning rules (``FLAGMEGA_SCHEDULE_TUNING_FILE`` or ``tuning``) always
    take strict priority over bundled platform ``[[schedule_rules]]``.
    """
    if hardware_or_target is None:
        return None, None
    if isinstance(hardware_or_target, str):
        target_name = hardware_or_target
        builtin_rules = _REGISTERED_RULES.get(target_name, ())
    else:
        target_name = hardware_or_target.target_name
        builtin_rules = hardware_or_target.schedule_rules or _REGISTERED_RULES.get(target_name, ())
    table = default_tuning_table() if tuning is None else tuning
    external = table.lookup_rules(target_name, problem, variant=variant, allowed_variants=allowed_variants)
    if external:
        return external[0], "external"
    if not external_only and builtin_rules:
        builtin = ScheduleTuningTable(rules=builtin_rules).lookup_rules(
            target_name, problem, variant=variant, allowed_variants=allowed_variants,
        )
        if builtin:
            return builtin[0], "builtin"
    return None, None


def lookup_schedule_rule(
    hardware_or_target: HardwareModel | str | None,
    problem: ScheduleProblem,
    *,
    variant: str | None = None,
    allowed_variants: Collection[str] | None = None,
    tuning: ScheduleTuningTable | None = None,
) -> ScheduleTuningRule | None:
    """Return the highest-specificity external or bundled rule matching ``problem``.

    When ``variant`` is set, only rules targeting that exact variant match.
    When ``allowed_variants`` is set (and ``variant`` is None), rules whose
    ``variant`` is in ``allowed_variants`` (or wildcard ``None``) compete by
    specificity, letting TOML ``[[schedule_rules]]`` select both the variant
    and its tile/warp/launch parameters in one lookup.
    """
    rule, _ = lookup_schedule_rule_with_source(
        hardware_or_target,
        problem,
        variant=variant,
        allowed_variants=allowed_variants,
        tuning=tuning,
    )
    return rule
