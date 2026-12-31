# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""File-size budgets, core API surface caps, and monotonic debt-ledger ratchet rules."""

from __future__ import annotations

import ast
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from flagmega.lint.core.ast_utils import name_of
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.ledger import (
    DEBT_RATCHET_RULE,
    FILE_SIZE_RULE,
    LEDGER_PATH,
    SURFACE_LIMITS,
    DebtLedger,
    ledger_finding,
    parse_ledger,
)
from flagmega.lint.core.sources import Finding, PythonSource, git

FILE_SIZE = FILE_SIZE_RULE
SURFACE_CAP = "budget/core-surface-cap"
DEBT_RATCHET = DEBT_RATCHET_RULE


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
    stages = sources.get("flagmega.compiler.core.stages")
    target = sources.get("flagmega.contracts.target")
    counts = {
        "max_op_definitions": sum(ops.values()),
        "max_nn_op_definitions": ops["nn"],
        "max_stages": sum(
            isinstance(node, ast.Call) and name_of(node.func) == "register_stage"
            for node in ast.walk(stages.tree)
        ) if stages else 0,
        "max_target_methods": _target_methods(target.tree) if target else 0,
        "max_jinja_templates": sum(
            path.parts[:3] == ("compiler", "core", "codegen") and path.suffix == ".jinja" for path in paths
        ),
    }
    for key, (limit, path) in SURFACE_LIMITS.items():
        actual = counts[key]
        ceiling = ledger.budgets.get(key, limit)
        if actual > ceiling:
            yield Finding(SURFACE_CAP, path.as_posix(), 1, f"{key}: actual {actual} exceeds ceiling {ceiling}")
        elif key in ledger.budgets and actual < ceiling:
            yield Finding(
                SURFACE_CAP, LEDGER_PATH.as_posix(), 1, f"stale budget {key}: actual {actual}, ceiling {ceiling}",
            )


def _size_debt(
    measures: Mapping[str, tuple[int, int]], exemptions: Mapping[str, set[str]], ledger: DebtLedger,
) -> Iterator[Finding]:
    for pattern, paths in exemptions.items():
        ceiling = ledger.sizes[pattern]
        if not paths:
            yield ledger_finding(f"stale debt-ledger entry for {FILE_SIZE}: {pattern} matches no budgeted paths")
        for path in paths:
            actual, limit = measures[path]
            if actual <= limit:
                yield ledger_finding(f"stale debt-ledger entry for {FILE_SIZE}: {path} is within {limit} LOC")
            elif actual > ceiling:
                yield Finding(DEBT_RATCHET, path, 1, f"{actual} LOC exceeds debt-ledger ceiling {ceiling} LOC")
            elif actual < ceiling:
                yield ledger_finding(f"stale debt-ledger ceiling for {path}: tighten {ceiling} LOC to {actual} LOC")


def _ledger_growth(ledger: DebtLedger, previous: DebtLedger) -> Iterator[Finding]:
    for key, ceiling in ledger.budgets.items():
        old = previous.budgets.get(key, SURFACE_LIMITS[key][0])
        if ceiling > old:
            yield ledger_finding(f"Budget {key} increased from {old} to {ceiling}")
    for path, ceiling in ledger.sizes.items():
        old = previous.sizes.get(path)
        if old is None or ceiling > old:
            message = f"New size exemption {path}" if old is None else f"LOC ceiling for {path} increased to {ceiling}"
            yield ledger_finding(message)
    for rule, patterns in ledger.files.items():
        for path in patterns - previous.files.get(rule, set()):
            yield ledger_finding(f"New rule exemption for {rule}: {path}")
        for path, counts in previous.occurrences.get(rule, {}).items():
            if path in patterns:
                current = ledger.occurrences.get(rule, {}).get(path)
                if current is None or current - counts:
                    yield ledger_finding(f"Occurrence allowance increased for {rule}: {path}")


def check_ratchet(
    root: Path, measures: Mapping[str, tuple[int, int]], exemptions: Mapping[str, set[str]],
    ledger: DebtLedger, structural_rules: Iterable[str],
) -> Iterator[Finding]:
    yield from ledger.failures
    yield from _size_debt(measures, exemptions, ledger)
    base = os.environ.get("FLAGMEGA_DEBT_BASE_REF")
    if base and git(root, "rev-parse", "--verify", f"{base}^{{tree}}") is None:
        yield ledger_finding(f"Cannot resolve debt-ledger baseline {base!r}")
        return
    if not base:
        top = git(root, "rev-parse", "--show-toplevel")
        if top is None or Path(os.fsdecode(top).strip()).resolve() != root:
            return
    previous = git(root, "show", f"{base or 'HEAD'}:{LEDGER_PATH.as_posix()}")
    if previous is not None:
        try:
            baseline = parse_ledger(previous.decode(), structural_rules)
        except ValueError as error:
            yield ledger_finding(f"Invalid baseline debt ledger: {error}")
        else:
            yield from _ledger_growth(ledger, baseline)


def run_file_size(ctx: LintContext) -> Iterator[Finding]:
    yield from check_size(ctx.size_measures, ctx.size_exemptions, ctx.ledger)


def run_surface_cap(ctx: LintContext) -> Iterator[Finding]:
    yield from check_surface(ctx.sources, ctx.paths, ctx.ledger)


def run_debt_ratchet(ctx: LintContext) -> Iterator[Finding]:
    yield from check_ratchet(
        ctx.repo_root, ctx.size_measures, ctx.size_exemptions, ctx.ledger, ctx.ledger_rule_ids,
    )


__all__ = [
    "DEBT_RATCHET",
    "FILE_SIZE",
    "SURFACE_CAP",
    "check_ratchet",
    "check_size",
    "check_surface",
    "run_debt_ratchet",
    "run_file_size",
    "run_surface_cap",
]
