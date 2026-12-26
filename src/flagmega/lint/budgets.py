# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Source budgets and temporary debt exemptions backed by measured limits."""

from __future__ import annotations

import ast
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flagmega.lint.anti_rot import FTT_ARCH
from flagmega.lint.architecture import name_of
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, git, line_count

FILE_SIZE = "budget/file-and-dir-size"
SURFACE_CAP = "budget/core-surface-cap"
DEBT_RATCHET = "ratchet/debt-ledger-monotonic"
LEDGER_PATH = Path("ci/debt-ledger.toml")
_SCHEMA = "flagmega.debt-ledger/v1"
_LIMITS = {".py": 500, ".h": 600, ".hpp": 600, ".jinja": 250}
_VENDOR_LIMIT = 5000
_SURFACE_LIMITS = {
    "max_op_definitions": (85, SOURCE_DIRECTORY),
    "max_nn_op_definitions": (22, SOURCE_DIRECTORY),
    "max_stages": (14, SOURCE_DIRECTORY / "stages.py"),
    "max_target_methods": (10, SOURCE_DIRECTORY / "contracts/target.py"),
    "max_jinja_templates": (110, SOURCE_DIRECTORY / "codegen"),
}
_GLOB_CHARS = frozenset("*?[")


def _ledger_finding(message: str) -> Finding:
    return Finding(DEBT_RATCHET, LEDGER_PATH.as_posix(), 1, message)


@dataclass
class DebtLedger:
    budgets: dict[str, int] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)
    files: dict[str, set[str]] = field(default_factory=dict)
    occurrences: dict[str, dict[str, Counter[str]]] = field(default_factory=dict)
    failures: list[Finding] = field(default_factory=list)


def _table(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a table")
    return value


def _counts(values: object, name: str) -> dict[str, int]:
    table = _table(values, name)
    if any(type(count) is not int or count < 0 for count in table.values()):
        raise ValueError(f"{name} must contain nonnegative integer ceilings")
    return table


def _source_pattern(value: object) -> bool:
    return (
        isinstance(value, str) and value.startswith("src/flagmega/")
        and ".." not in Path(value).parts and Path(value).as_posix() == value
    )


def _parse_ledger(text: str, structural_rules: Iterable[str]) -> DebtLedger:
    # Query imports lint's source helpers and supports startup without site packages.
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    document = tomllib.loads(text)
    meta = _table(document.get("meta", {}), "meta")
    schemas = [table["schema"] for table in (meta, document) if "schema" in table]
    if not schemas or any(schema != _SCHEMA for schema in schemas):
        raise ValueError(f"schema must be {_SCHEMA!r}")
    if unknown := document.keys() - {"schema", "meta", "budgets", "exemptions"}:
        raise ValueError(f"unknown debt-ledger field {min(unknown)!r}")
    budgets = _counts(document.get("budgets", {}), "budgets")
    if unknown := budgets.keys() - _SURFACE_LIMITS.keys():
        raise ValueError(f"unknown budget {min(unknown)!r}")
    exemptions = _table(document.get("exemptions", {}), "exemptions")
    sizes = _counts(exemptions.get(FILE_SIZE, {}), FILE_SIZE)
    if any(not _source_pattern(path) for path in sizes):
        raise ValueError(f"{FILE_SIZE} must use repository-relative source paths")
    ledger = DebtLedger(budgets, sizes)
    for rule in exemptions.keys() - {FILE_SIZE}:
        if rule not in structural_rules:
            raise ValueError(f"unknown exemption rule {rule!r}")
        table = _table(exemptions[rule], rule)
        paths = table.get("files")
        if (table.keys() - {"files", "occurrences"} or not isinstance(paths, list)
                or any(not _source_pattern(path) for path in paths) or len(paths) != len(set(paths))):
            raise ValueError(f"{rule} requires a list of unique repository-relative source paths or globs")
        ledger.files[rule] = set(paths)
        recorded = _table(table.get("occurrences", {}), f"{rule} occurrences")
        if recorded.keys() - ledger.files[rule] or any(_GLOB_CHARS.intersection(path) for path in recorded):
            raise ValueError(f"{rule} occurrences require an exact path in files")
        ledger.occurrences[rule] = {
            path: Counter(_counts(values, f"{rule} occurrences for {path}")) for path, values in recorded.items()
        }
    return ledger


def load_debt_ledger(root: Path, structural_rules: Iterable[str]) -> DebtLedger:
    try:
        return _parse_ledger((root / LEDGER_PATH).read_text(encoding="utf-8"), structural_rules)
    except FileNotFoundError:
        return DebtLedger()
    except (OSError, ValueError) as error:
        return DebtLedger(failures=[_ledger_finding(f"Invalid debt ledger: {error}")])


def _matched_paths(root: Path, pattern: str) -> set[str]:
    if not _GLOB_CHARS.intersection(pattern):
        return {pattern} if (root / pattern).is_file() else set()
    return {file.relative_to(root).as_posix() for file in root.glob(pattern) if file.is_file()}


def apply_rule_exemptions(
    root: Path, ledger: DebtLedger, rule: str, findings: Iterable[Finding],
) -> tuple[list[Finding], list[Finding]]:
    raw = sorted(set(findings))
    if not (patterns := ledger.files.get(rule)):
        return raw, []
    by_path: dict[str, list[Finding]] = defaultdict(list)
    for finding in raw:
        by_path[finding.path].append(finding)
    covered = set()
    stale = []
    for pattern in sorted(patterns):
        matches = _matched_paths(root, pattern)
        if not matches:
            reason = "matches no existing files"
        elif not by_path.keys() & matches:
            reason = "no longer triggers the rule"
        else:
            covered.update(matches)
            continue
        stale.append(_ledger_finding(f"stale debt-ledger entry for {rule}: {pattern} {reason}"))

    remaining = []
    occurrence_limits = ledger.occurrences.get(rule, {})
    for path, violations in by_path.items():
        if path not in covered:
            remaining.extend(violations)
        elif path in occurrence_limits:
            limits = occurrence_limits[path]
            counts: Counter[str] = Counter()
            for finding in violations:
                counts[finding.message] += 1
                if counts[finding.message] > limits[finding.message]:
                    remaining.append(finding)
            if limits - counts:
                stale.append(_ledger_finding(f"stale debt-ledger entry for {rule}: tighten occurrences for {path}"))
    return remaining, stale


def measure_sizes(root: Path, paths: Iterable[Path]) -> dict[str, tuple[int, int]]:
    measures = {}
    vendor_totals: Counter[Path] = Counter()
    for path in paths:
        limit = _LIMITS.get(path.suffix)
        vendor = path.is_relative_to(FTT_ARCH) and len(path.parts) > len(FTT_ARCH.parts) + 1
        if limit is None and not vendor:
            continue
        length = line_count(root / SOURCE_DIRECTORY / path)
        if limit is not None:
            measures[(SOURCE_DIRECTORY / path).as_posix()] = (length, limit)
        if vendor:
            vendor_totals[Path(*path.parts[:len(FTT_ARCH.parts) + 1])] += length
    for path, length in vendor_totals.items():
        measures[(SOURCE_DIRECTORY / path).as_posix()] = (length, _VENDOR_LIMIT)
    return measures


def check_size(
    measures: Mapping[str, tuple[int, int]], exemptions: Mapping[str, set[str]], ledger: DebtLedger,
) -> Iterator[Finding]:
    ceilings: dict[str, int] = {}
    for pattern, paths in exemptions.items():
        for path in paths:
            ceiling = ledger.sizes[pattern]
            ceilings[path] = min(ceilings.get(path, ceiling), ceiling)
    for path, (actual, limit) in measures.items():
        ceiling = ceilings.get(path, limit)
        if actual > ceiling:
            yield Finding(FILE_SIZE, path, 1, f"{actual} LOC exceeds {ceiling} LOC ceiling (target {limit} LOC)")


def _op_namespace(decorator: ast.Call) -> str:
    keywords = {keyword.arg: keyword.value for keyword in decorator.keywords}
    ns = keywords.get("namespace")
    if isinstance(ns, ast.Constant) and isinstance(ns.value, str):
        return ns.value
    name = decorator.args[0] if decorator.args else keywords.get("name")
    return name.value.partition(".")[0] if isinstance(name, ast.Constant) and isinstance(name.value, str) else ""


def _op_counts(sources: Iterable[PythonSource]) -> Counter[str]:
    namespaces: Counter[str] = Counter()
    for source in sources:
        if "op_definition" not in source.text:
            continue
        aliases = {"op_definition"} | {
            alias.asname for node in ast.walk(source.tree) if isinstance(node, ast.ImportFrom)
            for alias in node.names if alias.name == "op_definition" and alias.asname
        }
        for node in ast.walk(source.tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                for decorator in node.decorator_list:
                    if isinstance(decorator, ast.Call) and name_of(decorator.func) in aliases:
                        namespaces[_op_namespace(decorator)] += 1
    return namespaces


def _target_methods(tree: ast.Module) -> int:
    return sum(
        len({member.name for member in cls.body if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))})
        for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name in {"Target", "TargetPlugin"}
    )


def check_surface(
    sources: Mapping[str, PythonSource], paths: Iterable[Path], ledger: DebtLedger,
) -> Iterator[Finding]:
    ops = _op_counts(sources.values())
    stages = sources.get("flagmega.stages")
    target = sources.get("flagmega.contracts.target")
    counts = {
        "max_op_definitions": sum(ops.values()),
        "max_nn_op_definitions": ops["nn"],
        "max_stages": sum(
            isinstance(node, ast.Call) and name_of(node.func) == "register_stage"
            for node in ast.walk(stages.tree)
        ) if stages else 0,
        "max_target_methods": _target_methods(target.tree) if target else 0,
        "max_jinja_templates": sum(path.parts[0] == "codegen" and path.suffix == ".jinja" for path in paths),
    }
    for key, (limit, path) in _SURFACE_LIMITS.items():
        actual = counts[key]
        ceiling = ledger.budgets.get(key, limit)
        if actual > ceiling:
            yield Finding(SURFACE_CAP, path.as_posix(), 1, f"{key}: actual {actual} exceeds ceiling {ceiling}")
        elif key in ledger.budgets and actual < ceiling:
            yield Finding(
                SURFACE_CAP, LEDGER_PATH.as_posix(), 1, f"stale budget {key}: actual {actual}, ceiling {ceiling}",
            )


def size_exemptions(
    root: Path, measures: Mapping[str, tuple[int, int]], ledger: DebtLedger,
) -> dict[str, set[str]]:
    matches = {}
    for pattern in ledger.sizes:
        if _GLOB_CHARS.intersection(pattern):
            matches[pattern] = {path.relative_to(root).as_posix() for path in root.glob(pattern)} & measures.keys()
        else:
            matches[pattern] = {pattern} & measures.keys()
    return matches


def _size_debt(
    measures: Mapping[str, tuple[int, int]], exemptions: Mapping[str, set[str]], ledger: DebtLedger,
) -> Iterator[Finding]:
    for pattern, paths in exemptions.items():
        ceiling = ledger.sizes[pattern]
        if not paths:
            yield _ledger_finding(f"stale debt-ledger entry for {FILE_SIZE}: {pattern} matches no budgeted paths")
        for path in paths:
            actual, limit = measures[path]
            if actual <= limit:
                yield _ledger_finding(f"stale debt-ledger entry for {FILE_SIZE}: {path} is within {limit} LOC")
            elif actual > ceiling:
                yield Finding(DEBT_RATCHET, path, 1, f"{actual} LOC exceeds debt-ledger ceiling {ceiling} LOC")
            elif actual < ceiling:
                yield _ledger_finding(f"stale debt-ledger ceiling for {path}: tighten {ceiling} LOC to {actual} LOC")


def _ledger_growth(ledger: DebtLedger, previous: DebtLedger) -> Iterator[Finding]:
    for key, ceiling in ledger.budgets.items():
        old = previous.budgets.get(key, _SURFACE_LIMITS[key][0])
        if ceiling > old:
            yield _ledger_finding(f"Budget {key} increased from {old} to {ceiling}")
    for path, ceiling in ledger.sizes.items():
        old = previous.sizes.get(path)
        if old is None or ceiling > old:
            message = f"New size exemption {path}" if old is None else f"LOC ceiling for {path} increased to {ceiling}"
            yield _ledger_finding(message)
    for rule, patterns in ledger.files.items():
        for path in patterns - previous.files.get(rule, set()):
            yield _ledger_finding(f"New rule exemption for {rule}: {path}")
        for path, counts in previous.occurrences.get(rule, {}).items():
            if path in patterns:
                current = ledger.occurrences.get(rule, {}).get(path)
                if current is None or current - counts:
                    yield _ledger_finding(f"Occurrence allowance increased for {rule}: {path}")


def check_ratchet(
    root: Path, measures: Mapping[str, tuple[int, int]], exemptions: Mapping[str, set[str]],
    ledger: DebtLedger, structural_rules: Iterable[str],
) -> Iterator[Finding]:
    yield from ledger.failures
    yield from _size_debt(measures, exemptions, ledger)
    base = os.environ.get("FLAGMEGA_DEBT_BASE_REF")
    if base and git(root, "rev-parse", "--verify", f"{base}^{{tree}}") is None:
        yield _ledger_finding(f"Cannot resolve debt-ledger baseline {base!r}")
        return
    if not base:
        top = git(root, "rev-parse", "--show-toplevel")
        if top is None or Path(os.fsdecode(top).strip()).resolve() != root:
            return
    previous = git(root, "show", f"{base or 'HEAD'}:{LEDGER_PATH.as_posix()}")
    if previous is not None:
        try:
            baseline = _parse_ledger(previous.decode(), structural_rules)
        except ValueError as error:
            yield _ledger_finding(f"Invalid baseline debt ledger: {error}")
        else:
            yield from _ledger_growth(ledger, baseline)
