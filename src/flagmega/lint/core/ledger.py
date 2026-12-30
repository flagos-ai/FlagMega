# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic debt-ledger parsing, exemption matching, and file-size measurement."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flagmega.lint.core.sources import FTT_DIRECTORY, SOURCE_DIRECTORY, Finding, line_count
from flagmega.lint.core.vocab import FTT_ARCH

FILE_SIZE_RULE = "budget/file-and-dir-size"
DEBT_RATCHET_RULE = "ratchet/debt-ledger-monotonic"
LEDGER_PATH = Path("ci/debt-ledger.toml")
LEDGER_SCHEMA = "flagmega.debt-ledger/v1"
FILE_SIZE_LIMITS = {".py": 500, ".h": 600, ".hpp": 600, ".jinja": 250}
VENDOR_SIZE_LIMIT = 5000
SURFACE_LIMITS = {
    "max_op_definitions": (85, SOURCE_DIRECTORY),
    "max_nn_op_definitions": (22, SOURCE_DIRECTORY),
    "max_stages": (14, SOURCE_DIRECTORY / "compiler/core/stages.py"),
    "max_target_methods": (10, SOURCE_DIRECTORY / "contracts/target.py"),
    "max_jinja_templates": (110, SOURCE_DIRECTORY / "compiler/core/codegen"),
}
_GLOB_CHARS = frozenset("*?[")


def ledger_finding(message: str) -> Finding:
    return Finding(DEBT_RATCHET_RULE, LEDGER_PATH.as_posix(), 1, message)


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
        isinstance(value, str) and value.startswith(("src/flagmega/", "src/ftt/"))
        and ".." not in Path(value).parts and Path(value).as_posix() == value
    )


def parse_ledger(text: str, allowed_rules: Iterable[str]) -> DebtLedger:
    # Query imports lint's source helpers and supports startup without site packages.
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    document = tomllib.loads(text)
    meta = _table(document.get("meta", {}), "meta")
    schemas = [table["schema"] for table in (meta, document) if "schema" in table]
    if not schemas or any(schema != LEDGER_SCHEMA for schema in schemas):
        raise ValueError(f"schema must be {LEDGER_SCHEMA!r}")
    if unknown := document.keys() - {"schema", "meta", "budgets", "exemptions"}:
        raise ValueError(f"unknown debt-ledger field {min(unknown)!r}")
    budgets = _counts(document.get("budgets", {}), "budgets")
    if unknown := budgets.keys() - SURFACE_LIMITS.keys():
        raise ValueError(f"unknown budget {min(unknown)!r}")
    exemptions = _table(document.get("exemptions", {}), "exemptions")
    sizes = _counts(exemptions.get(FILE_SIZE_RULE, {}), FILE_SIZE_RULE)
    if any(not _source_pattern(path) for path in sizes):
        raise ValueError(f"{FILE_SIZE_RULE} must use repository-relative source paths")
    ledger = DebtLedger(budgets, sizes)
    allowed = set(allowed_rules)
    for rule in exemptions.keys() - {FILE_SIZE_RULE}:
        if rule not in allowed:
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


def load_debt_ledger(root: Path, allowed_rules: Iterable[str]) -> DebtLedger:
    try:
        return parse_ledger((root / LEDGER_PATH).read_text(encoding="utf-8"), allowed_rules)
    except FileNotFoundError:
        return DebtLedger()
    except (OSError, ValueError) as error:
        return DebtLedger(failures=[ledger_finding(f"Invalid debt ledger: {error}")])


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
    covered: set[str] = set()
    stale: list[Finding] = []
    for pattern in sorted(patterns):
        matches = _matched_paths(root, pattern)
        if not matches:
            reason = "matches no existing files"
        elif not by_path.keys() & matches:
            reason = "no longer triggers the rule"
        else:
            covered.update(matches)
            continue
        stale.append(ledger_finding(f"stale debt-ledger entry for {rule}: {pattern} {reason}"))

    remaining: list[Finding] = []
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
                stale.append(ledger_finding(f"stale debt-ledger entry for {rule}: tighten occurrences for {path}"))
    return remaining, stale


def measure_sizes(
    root: Path, paths: Iterable[Path], ftt_paths: Iterable[Path] = (),
) -> dict[str, tuple[int, int]]:
    measures: dict[str, tuple[int, int]] = {}
    vendor_totals: Counter[Path] = Counter()
    for path in paths:
        limit = FILE_SIZE_LIMITS.get(path.suffix)
        if limit is None:
            continue
        length = line_count(root / SOURCE_DIRECTORY / path)
        measures[(SOURCE_DIRECTORY / path).as_posix()] = (length, limit)
    for path in ftt_paths:
        limit = FILE_SIZE_LIMITS.get(path.suffix)
        vendor = path.is_relative_to(FTT_ARCH) and len(path.parts) > len(FTT_ARCH.parts) + 1
        if limit is None and not vendor:
            continue
        length = line_count(root / FTT_DIRECTORY / path)
        if limit is not None:
            measures[(FTT_DIRECTORY / path).as_posix()] = (length, limit)
        if vendor:
            vendor_totals[Path(*path.parts[:len(FTT_ARCH.parts) + 1])] += length
    for path, length in vendor_totals.items():
        measures[(FTT_DIRECTORY / path).as_posix()] = (length, VENDOR_SIZE_LIMIT)
    return measures


def size_exemptions(
    root: Path, measures: Mapping[str, tuple[int, int]], ledger: DebtLedger,
) -> dict[str, set[str]]:
    matches: dict[str, set[str]] = {}
    for pattern in ledger.sizes:
        if _GLOB_CHARS.intersection(pattern):
            matches[pattern] = {path.relative_to(root).as_posix() for path in root.glob(pattern)} & measures.keys()
        else:
            matches[pattern] = {pattern} & measures.keys()
    return matches


__all__ = [
    "DEBT_RATCHET_RULE",
    "DebtLedger",
    "FILE_SIZE_LIMITS",
    "FILE_SIZE_RULE",
    "LEDGER_PATH",
    "LEDGER_SCHEMA",
    "SURFACE_LIMITS",
    "VENDOR_SIZE_LIMIT",
    "apply_rule_exemptions",
    "ledger_finding",
    "load_debt_ledger",
    "measure_sizes",
    "parse_ledger",
    "size_exemptions",
]
