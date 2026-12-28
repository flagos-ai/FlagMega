# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Commands to validate and export declarative schedule and fusion tuning rules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from flagmega.compiler.targets.core.hardware_model import _SPEC_ROOT, _TARGET_ALIASES, load_hardware_model
from flagmega.contracts.fusion_policy import (
    ALL_FUSION_PATTERNS,
    FUSION_ACTIONS,
    FUSION_TUNING_SCHEMA,
    FusionRule,
    FusionTuningTable,
    validate_fusion_rule,
)
from flagmega.contracts.schedule_solver import ScheduleCandidate, validate_schedule_rule
from flagmega.contracts.schedule_tuning import ScheduleTuningRule, ScheduleTuningTable
from flagmega.optimize.core.errors import TaskError


def _parse_range_arg(raw: str | None, flag: str) -> tuple[int, int] | None:
    if raw is None:
        return None
    text = raw.strip().strip("[]()")
    parts = [part.strip() for part in text.split(",") if part.strip()]
    try:
        values = [int(part) for part in parts]
    except ValueError as error:
        raise TaskError(f"{flag} must be INT or MIN,MAX, got {raw!r}") from error
    if len(values) == 1 and values[0] >= 1:
        return (values[0], values[0])
    if len(values) == 2 and 1 <= values[0] <= values[1]:
        return (values[0], values[1])
    raise TaskError(f"{flag} must be a positive INT or MIN,MAX with MIN <= MAX, got {raw!r}")


def _parse_extra_params(items: list[str]) -> tuple[tuple[str, Any], ...]:
    parsed: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise TaskError(f"--extra-param must use KEY=VALUE, got {item!r}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise TaskError(f"--extra-param key cannot be empty in {item!r}")
        raw_value = raw_value.strip()
        lower = raw_value.lower()
        if lower == "true":
            value: Any = True
        elif lower == "false":
            value = False
        else:
            try:
                value = int(raw_value)
            except ValueError:
                try:
                    value = float(raw_value)
                except ValueError:
                    value = raw_value
        parsed[key] = value
    return tuple(sorted(parsed.items()))


def _target_toml_path(target_name: str) -> Path:
    relative = _TARGET_ALIASES.get(target_name, target_name.replace("-", "/", 1))
    path = (_SPEC_ROOT / relative).with_suffix(".toml")
    if not path.is_file():
        raise TaskError(f"Unknown target profile {target_name!r} (expected {path})")
    return path


def _read_raw_doc(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
            import tomli as tomllib
        return tomllib.loads(text)
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Tuning document must be a JSON object.")
        return data
    raise ValueError(f"Unsupported tuning extension {path.suffix!r}; use .toml or .json.")


def _load_rules_for_validation(
    path: Path,
) -> tuple[str | None, tuple[ScheduleTuningRule, ...], tuple[FusionRule, ...]]:
    if not path.is_file():
        raise TaskError(f"Tuning file {path} does not exist")
    raw = _read_raw_doc(path)
    if path.suffix.lower() == ".toml" and "target_name" in raw and "compute" in raw:
        model = load_hardware_model(path)
        return model.target_name, model.schedule_rules, model.fusion.rules
    if raw.get("schema") == FUSION_TUNING_SCHEMA:
        return None, (), FusionTuningTable.from_data(raw).rules
    return None, ScheduleTuningTable.from_data(raw).rules, ()


def _validate_file(path: Path, target_override: str | None) -> tuple[dict[str, Any], list[str]]:
    try:
        profile_target, schedule_rules, fusion_rules = _load_rules_for_validation(path)
    except (OSError, ValueError) as error:
        raise TaskError(f"Failed to parse tuning file {path}: {error}") from error

    errors: list[dict[str, Any]] = []
    for index, rule in enumerate(schedule_rules):
        target_name = target_override or rule.target or profile_target
        if target_name is None:
            continue
        try:
            hardware = load_hardware_model(target_name)
        except ValueError as error:
            errors.append({"kind": "schedule", "index": index, "target": target_name, "error": str(error)})
            continue
        reason = validate_schedule_rule(hardware, rule)
        if reason is not None:
            errors.append({
                "kind": "schedule",
                "index": index,
                "target": target_name,
                "variant": rule.variant,
                "op_kind": rule.op_kind,
                "error": reason,
            })
    for index, rule in enumerate(fusion_rules):
        target_name = target_override or rule.target or profile_target
        if target_name is None:
            continue
        try:
            hardware = load_hardware_model(target_name)
        except ValueError as error:
            errors.append({"kind": "fusion", "index": index, "target": target_name, "error": str(error)})
            continue
        reason = validate_fusion_rule(hardware, rule)
        if reason is not None:
            errors.append({
                "kind": "fusion",
                "index": index,
                "target": target_name,
                "pattern": rule.pattern,
                "action": rule.action,
                "error": reason,
            })

    total = len(schedule_rules) + len(fusion_rules)
    passed = not errors
    data = {
        "file": str(path.resolve()),
        "checked": total,
        "checked_schedule": len(schedule_rules),
        "checked_fusion": len(fusion_rules),
        "pass": passed,
        "errors": errors,
    }
    lines = [
        f"tuning validate {path}: {'pass' if passed else 'fail'} "
        f"({len(schedule_rules)} schedule, {len(fusion_rules)} fusion rule(s), {len(errors)} error(s))"
    ]
    for item in errors:
        lines.append(f"  {item['kind']}[{item['index']}] ({item['target']}): {item['error']}")
    return data, lines


def _export_rule(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    try:
        hardware = load_hardware_model(args.target)
    except ValueError as error:
        raise TaskError(str(error)) from error
    candidate = ScheduleCandidate(
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        tile_k=args.tile_k,
        split_k=args.split_k,
        num_warps=args.num_warps,
        num_stages=args.num_stages,
        vector_width=args.vector_width,
        use_pdl=args.use_pdl,
        layout_hint=args.layout_hint,
        maxnreg=args.maxnreg,
    )
    rule = ScheduleTuningRule(
        candidate=candidate,
        target=hardware.target_name,
        op_kind=args.op_kind,
        dtype=args.dtype,
        weight_encoding=args.weight_encoding,
        activation_encoding=args.activation_encoding,
        fusion_role=args.fusion_role,
        variant=args.variant,
        m_range=_parse_range_arg(args.m_range, "--m-range"),
        n_range=_parse_range_arg(args.n_range, "--n-range"),
        k_range=_parse_range_arg(args.k_range, "--k-range"),
        extra_params=_parse_extra_params(args.extra_params),
        rationale=args.rationale.strip(),
    )
    if not rule.rationale:
        raise TaskError("--rationale must be a nonempty measured justification")
    reason = validate_schedule_rule(hardware, rule)
    if reason is not None:
        raise TaskError(f"Schedule rule is infeasible on {hardware.target_name}: {reason}")

    written: str | None = None
    if args.append_target_toml:
        target_path = _target_toml_path(hardware.target_name)
        block = rule.to_toml_block(table_name="schedule_rules", omit_target=True)
        existing = target_path.read_text(encoding="utf-8")
        sep = "\n" if existing.endswith("\n") else "\n\n"
        target_path.write_text(existing + sep + block, encoding="utf-8")
        written = str(target_path)
    elif args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        existing_rules = ScheduleTuningTable.load(output_path).rules if output_path.is_file() else ()
        table = ScheduleTuningTable(rules=(*existing_rules, rule))
        if output_path.suffix.lower() == ".json":
            output_path.write_text(json.dumps(table.to_data(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        elif output_path.suffix.lower() == ".toml":
            output_path.write_text(table.to_toml(), encoding="utf-8")
        else:
            raise TaskError(f"Unsupported tuning output extension {output_path.suffix!r}; use .toml or .json")
        written = str(output_path)

    block_text = rule.to_toml_block(table_name="schedule_rules" if args.append_target_toml else "rules",
                                    omit_target=args.append_target_toml)
    data = {
        "target": hardware.target_name,
        "rule": rule.to_data(),
        "written": written,
        "toml": block_text,
    }
    lines = (
        [f"exported schedule rule for {hardware.target_name} to {written}"]
        if written
        else block_text.rstrip("\n").splitlines()
    )
    return data, lines


def _export_fusion_rule(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    try:
        hardware = load_hardware_model(args.target)
    except ValueError as error:
        raise TaskError(str(error)) from error
    if args.pattern not in ALL_FUSION_PATTERNS:
        raise TaskError(f"Unknown fusion pattern {args.pattern!r}; expected one of {sorted(ALL_FUSION_PATTERNS)}")
    if args.action not in FUSION_ACTIONS:
        raise TaskError(f"Unknown fusion action {args.action!r}; expected one of {sorted(FUSION_ACTIONS)}")
    rationale = args.rationale.strip()
    if not rationale:
        raise TaskError("--rationale must be a nonempty measured justification")
    try:
        rule = FusionRule(
            pattern=args.pattern,
            action=args.action,
            target=hardware.target_name,
            dtype=args.dtype,
            weight_encoding=args.weight_encoding,
            m_range=_parse_range_arg(args.m_range, "--m-range"),
            n_range=_parse_range_arg(args.n_range, "--n-range"),
            ops_range=_parse_range_arg(args.ops_range, "--ops-range"),
            min_savings_bytes=args.min_savings_bytes,
            min_benefit_us=args.min_benefit_us,
            max_region_ops=args.max_region_ops,
            max_live_intermediates=args.max_live_intermediates,
            rationale=rationale,
        )
    except ValueError as error:
        raise TaskError(str(error)) from error
    reason = validate_fusion_rule(hardware, rule)
    if reason is not None:
        raise TaskError(f"Fusion rule is invalid on {hardware.target_name}: {reason}")

    written: str | None = None
    if args.append_target_toml:
        target_path = _target_toml_path(hardware.target_name)
        block = rule.to_toml_block(table_name="fusion_rules", omit_target=True)
        existing = target_path.read_text(encoding="utf-8")
        sep = "\n" if existing.endswith("\n") else "\n\n"
        target_path.write_text(existing + sep + block, encoding="utf-8")
        written = str(target_path)
    elif args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        existing_rules = FusionTuningTable.load(output_path).rules if output_path.is_file() else ()
        table = FusionTuningTable(rules=(*existing_rules, rule))
        if output_path.suffix.lower() == ".json":
            output_path.write_text(json.dumps(table.to_data(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        elif output_path.suffix.lower() == ".toml":
            output_path.write_text(table.to_toml(), encoding="utf-8")
        else:
            raise TaskError(f"Unsupported tuning output extension {output_path.suffix!r}; use .toml or .json")
        written = str(output_path)

    block_text = rule.to_toml_block(table_name="fusion_rules" if args.append_target_toml else "rules",
                                    omit_target=args.append_target_toml)
    data = {
        "target": hardware.target_name,
        "rule": rule.to_data(),
        "written": written,
        "toml": block_text,
    }
    lines = (
        [f"exported fusion rule for {hardware.target_name} to {written}"]
        if written
        else block_text.rstrip("\n").splitlines()
    )
    return data, lines


def _cmd_tuning(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if args.tuning_command == "validate":
        return _validate_file(Path(args.file).expanduser(), args.target)
    if args.tuning_command == "export":
        return _export_rule(args)
    if args.tuning_command == "export-fusion":
        return _export_fusion_rule(args)
    raise TaskError(f"unknown tuning command {args.tuning_command!r}")
