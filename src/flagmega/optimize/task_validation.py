# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate the frozen optimization task contract."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NoReturn

from flagmega.optimize.errors import TaskError

DEVICE_VENDORS = ("nvidia", "amd", "iluvatar", "ascend", "espressif", "spacemit")


METRIC_DIRECTIONS = ("higher", "lower")


WORKLOAD_MODES = ("decode", "prefill", "inference")


VERIFIER_MODES = ("async", "sync", "none")


def _fail(path: str, message: str) -> NoReturn:
    raise TaskError(f"{path}: {message}")


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(path, "must be a mapping")
    return value


def _exact_keys(value: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        _fail(path, f"unknown key(s): {', '.join(unknown)}")


def _nonempty(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a non-empty string")
    return value


def _placeholder(value: Any) -> bool:
    """A draft may keep ``ASK``/``USER_SUPPLIED`` until ``freeze``."""

    from flagmega.optimize.task import ASK, USER_SUPPLIED

    return isinstance(value, str) and value.strip() in {ASK, USER_SUPPLIED}


def _flag(value: Any, path: str) -> bool:
    if _placeholder(value):
        return False
    if type(value) is not bool:
        _fail(path, "must be true or false")
    return value


def _number(value: Any, path: str, *, minimum: float | None = None, positive: bool = False) -> float:
    if _placeholder(value):
        return 0.0
    if type(value) not in (int, float) or not math.isfinite(value):
        _fail(path, "must be a finite number")
    if positive and value <= 0:
        _fail(path, "must be positive")
    if minimum is not None and value < minimum:
        _fail(path, f"must be >= {minimum}")
    return float(value)


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if _placeholder(value):
        return 0
    if type(value) is not int or value < minimum:
        _fail(path, f"must be an integer >= {minimum}")
    return value


def _enum(value: Any, allowed: tuple[str, ...], path: str) -> str:
    if _placeholder(value):
        return str(value)
    if value not in allowed:
        _fail(path, f"must be one of {', '.join(allowed)}")
    return str(value)


def _validate_model(data: Mapping[str, Any]) -> None:
    model = _mapping(data.get("model"), "model")
    _exact_keys(model, {"checkpoint", "precision", "notes"}, "model")
    _nonempty(model.get("checkpoint"), "model.checkpoint")
    _nonempty(model.get("precision"), "model.precision")


def _validate_device(data: Mapping[str, Any]) -> None:
    device = _mapping(data.get("device"), "device")
    _exact_keys(device, {"vendor", "model", "count"}, "device")
    _enum(device.get("vendor"), DEVICE_VENDORS, "device.vendor")
    _nonempty(device.get("model"), "device.model")
    count = device.get("count")
    if count != "auto":
        _integer(count, "device.count", minimum=1)


def _validate_workload(data: Mapping[str, Any]) -> None:
    workload = _mapping(data.get("workload"), "workload")
    _exact_keys(workload, {"mode", "batch", "prompt_len", "gen_len"}, "workload")
    _enum(workload.get("mode"), WORKLOAD_MODES, "workload.mode")
    _integer(workload.get("batch"), "workload.batch", minimum=1)
    _integer(workload.get("prompt_len"), "workload.prompt_len")
    _integer(workload.get("gen_len"), "workload.gen_len", minimum=1)


def _validate_metric(data: Mapping[str, Any]) -> None:
    metric = _mapping(data.get("metric"), "metric")
    _exact_keys(metric, {"name", "direction", "unit", "boundary"}, "metric")
    _nonempty(metric.get("name"), "metric.name")
    _nonempty(metric.get("unit"), "metric.unit")
    _enum(metric.get("direction"), METRIC_DIRECTIONS, "metric.direction")
    _nonempty(metric.get("boundary"), "metric.boundary")


def _validate_goal(data: Mapping[str, Any]) -> None:
    goal = _mapping(data.get("goal"), "goal")
    _exact_keys(goal, {"target", "sota"}, "goal")
    target = goal.get("target")
    if target is not None:
        _number(target, "goal.target", minimum=0.0)
    sota = _mapping(goal.get("sota"), "goal.sota")
    _exact_keys(sota, {"e2e_stack", "per_op_oracle", "ratio"}, "goal.sota")
    _nonempty(sota.get("e2e_stack"), "goal.sota.e2e_stack")
    _flag(sota.get("per_op_oracle"), "goal.sota.per_op_oracle")
    ratio = _number(sota.get("ratio"), "goal.sota.ratio", positive=True)
    if ratio > 1.0:
        _fail("goal.sota.ratio", "must be <= 1.0")


def _validate_sota(data: Mapping[str, Any]) -> None:
    sota = _mapping(data.get("sota"), "sota")
    _exact_keys(sota, {"allow_network", "candidates"}, "sota")
    _flag(sota.get("allow_network"), "sota.allow_network")
    candidates = sota.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        _fail("sota.candidates", "must be a non-empty list")
    seen: set[str] = set()
    for index, candidate in enumerate(candidates):
        path = f"sota.candidates[{index}]"
        item = _mapping(candidate, path)
        _exact_keys(item, {"name", "repo", "commit", "notes"}, path)
        name = _nonempty(item.get("name"), f"{path}.name")
        if name in seen:
            _fail(f"{path}.name", f"duplicate candidate {name!r}")
        seen.add(name)
        _nonempty(item.get("repo"), f"{path}.repo")
        if "commit" in item:
            _nonempty(item["commit"], f"{path}.commit")


def _validate_budgets(data: Mapping[str, Any]) -> None:
    budgets = _mapping(data.get("budgets"), "budgets")
    _exact_keys(
        budgets,
        {
            "stage1_hours",
            "stage2_hours",
            "max_big_loops",
            "max_attempts_per_kernel",
            "no_gain_rounds",
            "max_parallel_jobs",
            "noise_pct",
        },
        "budgets",
    )
    _number(budgets.get("stage1_hours"), "budgets.stage1_hours", positive=True)
    _number(budgets.get("stage2_hours"), "budgets.stage2_hours", positive=True)
    _integer(budgets.get("max_big_loops"), "budgets.max_big_loops", minimum=1)
    _integer(budgets.get("max_attempts_per_kernel"), "budgets.max_attempts_per_kernel", minimum=1)
    _integer(budgets.get("no_gain_rounds"), "budgets.no_gain_rounds", minimum=1)
    if "max_parallel_jobs" in budgets:
        _integer(budgets["max_parallel_jobs"], "budgets.max_parallel_jobs", minimum=1)
    if "noise_pct" in budgets:
        _number(budgets["noise_pct"], "budgets.noise_pct", minimum=0.0)


def _validate_acceptance(data: Mapping[str, Any]) -> None:
    acceptance = _mapping(data.get("acceptance"), "acceptance")
    _exact_keys(acceptance, {"numerics", "verifier"}, "acceptance")
    _nonempty(acceptance.get("numerics"), "acceptance.numerics")
    _enum(acceptance.get("verifier"), VERIFIER_MODES, "acceptance.verifier")


def _validate_stop(data: Mapping[str, Any]) -> None:
    stop = _mapping(data.get("stop"), "stop")
    _exact_keys(stop, {"target_metric", "no_gain_rounds", "max_hours"}, "stop")
    if stop.get("target_metric") is not None:
        _number(stop["target_metric"], "stop.target_metric", minimum=0.0)
    _integer(stop.get("no_gain_rounds"), "stop.no_gain_rounds", minimum=1)
    _number(stop.get("max_hours"), "stop.max_hours", positive=True)


def _validate_analysis(data: Mapping[str, Any]) -> None:
    """``analysis`` narrows the rule packs the run freezes at stage 1.

    Every name is resolved against the registered packs, so a typo fails at
    freeze instead of surfacing as an empty analysis later.
    """

    if "analysis" not in data:
        return
    from flagmega.analyze.engine import registered_packs

    analysis = _mapping(data.get("analysis"), "analysis")
    _exact_keys(analysis, {"packs", "rules"}, "analysis")
    packs = analysis.get("packs", [])
    rules = analysis.get("rules", [])
    if not isinstance(packs, list):
        _fail("analysis.packs", "must be a list of pack names")
    if not isinstance(rules, list):
        _fail("analysis.rules", "must be a list of rule names")
    registered = registered_packs()
    known_packs = {pack.name for pack in registered}
    known_rules = {rule.name for pack in registered for rule in pack.rules}
    for index, name in enumerate(packs):
        _nonempty(name, f"analysis.packs[{index}]")
        if name not in known_packs:
            _fail(
                f"analysis.packs[{index}]",
                f"unknown pack {name!r}; registered packs: {', '.join(sorted(known_packs))}",
            )
    for index, name in enumerate(rules):
        _nonempty(name, f"analysis.rules[{index}]")
        if name not in known_rules:
            _fail(
                f"analysis.rules[{index}]",
                f"unknown rule {name!r}; registered rules: {', '.join(sorted(known_rules))}",
            )


def validate_task(data: Any) -> dict[str, Any]:
    """Validate a task contract and return it unchanged."""

    from flagmega.optimize.task import TASK_SCHEMA

    document = _mapping(data, "task")
    _exact_keys(
        document,
        {
            "schema",
            "task",
            "work_dir",
            "model",
            "device",
            "workload",
            "metric",
            "goal",
            "sota",
            "budgets",
            "acceptance",
            "stop",
            "notes",
            "analysis",
        },
        "task",
    )
    if document.get("schema") != TASK_SCHEMA:
        _fail("schema", f"must be {TASK_SCHEMA!r}")
    _nonempty(document.get("task"), "task")
    if "work_dir" in document:
        _nonempty(document["work_dir"], "work_dir")
    if "notes" in document:
        _nonempty(document["notes"], "notes")
    _validate_model(document)
    _validate_device(document)
    _validate_workload(document)
    _validate_metric(document)
    _validate_goal(document)
    _validate_sota(document)
    _validate_budgets(document)
    _validate_acceptance(document)
    _validate_stop(document)
    _validate_targets(document)
    _validate_analysis(document)
    return dict(document)


def _validate_targets(data: Mapping[str, Any]) -> None:
    """``goal.target`` and ``stop.target_metric`` name the same number when both are set."""

    goal = (data.get("goal") or {}).get("target")
    stop = (data.get("stop") or {}).get("target_metric")
    if _placeholder(goal) or _placeholder(stop) or goal is None or stop is None:
        return
    if float(goal) != float(stop):
        _fail(
            "stop.target_metric",
            f"must equal goal.target ({goal}); one target drives both the brief and the stop rule",
        )


def unresolved_paths(value: Any, prefix: str = "") -> list[str]:
    """Return every path whose value still asks the user a question."""

    from flagmega.optimize.task import ASK, USER_SUPPLIED

    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found.extend(unresolved_paths(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(unresolved_paths(item, f"{prefix}[{index}]"))
    elif isinstance(value, str) and value.strip() in {ASK, USER_SUPPLIED}:
        found.append(prefix)
    return found
