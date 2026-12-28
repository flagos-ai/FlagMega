# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic source checks shared by the CLI and optimization gates."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from flagmega.lint.anti_rot import (
    CROSS_BACKEND,
    FTT_BOUNDARY,
    MODEL_MAGIC,
    NO_TIR_FUSION,
    OPAQUE_ARTIFACTS,
    POST_CODEGEN_FUSION,
    RUNTIME_KERNELS,
    check_cross_backend,
    check_ftt_boundary,
    check_model_magic,
    check_no_tir_fusion,
    check_opaque_artifacts,
    check_post_codegen_fusion,
    check_runtime_kernels,
)
from flagmega.lint.architecture import (
    ABI_CORE_PURITY,
    CORE_PURITY,
    NO_DIRECT_DRIVER_IN_MEMORY,
    PLUGIN_ISOLATION,
    PORTABLE_TEMPLATE_PURITY,
    RUNTIME_ISOLATION,
    SCHEDULE_CONFIG_PURITY,
    check_abi_core_purity,
    check_no_direct_driver_in_memory,
    check_plugins,
    check_portable_template_purity,
    check_purity,
    check_runtime,
    check_schedule_config_purity,
)
from flagmega.lint.budgets import (
    DEBT_RATCHET,
    FILE_SIZE,
    SURFACE_CAP,
    apply_rule_exemptions,
    check_ratchet,
    check_size,
    check_surface,
    load_debt_ledger,
    measure_sizes,
    size_exemptions,
)
from flagmega.lint.hygiene import MODULE_HYGIENE, check_hygiene
from flagmega.lint.layers import LAYER_DAG, check_layers
from flagmega.lint.safety import SAFETY, check_safety
from flagmega.lint.slices import MODULE_SLICE_BOUNDARIES, check_module_slice_boundaries
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, changed_paths, find_repo_root, source_cache
from flagmega.lint.static import JINJA_AST, STUBS_AND_TYPES, check_jinja, check_stubs_and_types
from flagmega.lint.style import STYLE, check_style
from flagmega.lint.taxonomy import (
    DTYPE_VOCAB,
    FILE_EXTENSION_AND_PARTIALS,
    MAX_FLAT_FILES,
    NO_REDUNDANT_AFFIX,
    PLATFORM_PLACEMENT,
    PLATFORM_VOCAB,
    TRANSFORM_VERB_PREFIX,
    check_dtype_vocab,
    check_file_extension_and_partials,
    check_max_flat_files,
    check_no_redundant_affix,
    check_platform_placement,
    check_platform_vocab,
    check_transform_verb_prefix,
    taxonomy_paths,
)

__all__ = ["LINT_SCHEMA", "PACKS", "RULES", "evaluate_lint_gate", "find_repo_root"]

LINT_SCHEMA = "flagmega.lint/v1"
TAXONOMY_RULES = (
    PLATFORM_VOCAB, PLATFORM_PLACEMENT, NO_REDUNDANT_AFFIX, DTYPE_VOCAB,
    MAX_FLAT_FILES, FILE_EXTENSION_AND_PARTIALS, TRANSFORM_VERB_PREFIX,
)
_STRUCTURAL_RULES = (
    RUNTIME_KERNELS, CROSS_BACKEND, MODEL_MAGIC, OPAQUE_ARTIFACTS, POST_CODEGEN_FUSION, NO_TIR_FUSION,
    FTT_BOUNDARY, ABI_CORE_PURITY, PORTABLE_TEMPLATE_PURITY, SCHEDULE_CONFIG_PURITY,
    NO_DIRECT_DRIVER_IN_MEMORY, MODULE_SLICE_BOUNDARIES,
)
_V2_RULES = {*_STRUCTURAL_RULES, FILE_SIZE, SURFACE_CAP, DEBT_RATCHET}
RULES = (
    LAYER_DAG, CORE_PURITY, PLUGIN_ISOLATION, RUNTIME_ISOLATION, MODULE_HYGIENE,
    *_STRUCTURAL_RULES,
    *TAXONOMY_RULES,
    JINJA_AST, STUBS_AND_TYPES, SAFETY, STYLE,
    FILE_SIZE, SURFACE_CAP, DEBT_RATCHET,
)
PACKS = ("arch", "taxonomy", "static", "style", "budget", "ratchet")
_PYTHON_RULES = set(RULES) - {
    JINJA_AST, STYLE, *TAXONOMY_RULES, OPAQUE_ARTIFACTS, FTT_BOUNDARY, PORTABLE_TEMPLATE_PURITY, FILE_SIZE,
}


def _selected_rules(packs: Iterable[str], rules: Iterable[str]) -> tuple[str, ...]:
    pack_filter = set(packs)
    rule_filter = set(rules)
    invalid = (pack_filter - set(PACKS)) | (rule_filter - set(RULES))
    if invalid:
        raise ValueError("Unknown lint rules or packs: " + ", ".join(sorted(invalid)))
    return tuple(rule for rule in RULES if (not pack_filter or rule.split("/")[0] in pack_filter)
                 and (not rule_filter or rule in rule_filter))


def _is_colocated_test(relative: Path) -> bool:
    return "tests" in relative.parts


def _read_sources(root: Path) -> tuple[dict[str, PythonSource], list[Finding]]:
    sources = {}
    failures = []
    cache = source_cache(root.parents[1])
    for file in sorted(root.rglob("*.py")):
        if _is_colocated_test(file.relative_to(root)):
            continue
        try:
            source = PythonSource.read(file, root, cache)
        except (OSError, UnicodeError, SyntaxError, ImportError) as error:
            path = SOURCE_DIRECTORY / file.relative_to(root)
            failures.append(Finding(SAFETY, path.as_posix(), getattr(error, "lineno", None) or 1, str(error)))
        else:
            sources[source.module] = source
    cache.save()
    return sources, failures


def _check(root: Path, rules: tuple[str, ...], changed: set[Path]) -> Iterator[Finding]:
    source_root = root / SOURCE_DIRECTORY
    sources, failures = _read_sources(source_root) if _PYTHON_RULES.intersection(rules) else ({}, [])
    yield from failures
    paths = taxonomy_paths(source_root) if set(TAXONOMY_RULES).intersection(rules) else ()
    checks = {
        LAYER_DAG: lambda: check_layers(sources),
        CORE_PURITY: lambda: check_purity(sources, source_root),
        PLUGIN_ISOLATION: lambda: check_plugins(sources),
        RUNTIME_ISOLATION: lambda: check_runtime(sources),
        MODULE_HYGIENE: lambda: check_hygiene(sources, source_root, changed),
        PLATFORM_VOCAB: lambda: check_platform_vocab(paths),
        PLATFORM_PLACEMENT: lambda: check_platform_placement(paths),
        NO_REDUNDANT_AFFIX: lambda: check_no_redundant_affix(paths),
        DTYPE_VOCAB: lambda: check_dtype_vocab(paths),
        MAX_FLAT_FILES: lambda: check_max_flat_files(paths),
        FILE_EXTENSION_AND_PARTIALS: lambda: check_file_extension_and_partials(source_root, paths),
        TRANSFORM_VERB_PREFIX: lambda: check_transform_verb_prefix(paths),
        JINJA_AST: lambda: check_jinja(root),
        STUBS_AND_TYPES: lambda: check_stubs_and_types(sources, root, changed),
        SAFETY: lambda: check_safety(sources, root, changed),
        STYLE: lambda: check_style(root, changed),
    }
    for rule in rules:
        if rule not in _V2_RULES:
            yield from checks[rule]()
    if _V2_RULES.intersection(rules):
        yield from _check_v2(root, rules, sources)


def _check_v2(root: Path, rules: tuple[str, ...], sources: dict[str, PythonSource]) -> Iterator[Finding]:
    source_root = root / SOURCE_DIRECTORY
    paths = tuple(
        rel for path in source_root.rglob("*")
        if path.is_file() and path.suffix not in {".pyc", ".pyo"}
        and not _is_colocated_test(rel := path.relative_to(source_root))
    )
    ledger = load_debt_ledger(root, _STRUCTURAL_RULES)
    checks = {
        RUNTIME_KERNELS: lambda: check_runtime_kernels(source_root, paths, sources.values()),
        CROSS_BACKEND: lambda: check_cross_backend(paths, sources.values()),
        MODEL_MAGIC: lambda: check_model_magic(sources.values()),
        OPAQUE_ARTIFACTS: lambda: check_opaque_artifacts(paths),
        POST_CODEGEN_FUSION: lambda: check_post_codegen_fusion(sources.values()),
        NO_TIR_FUSION: lambda: check_no_tir_fusion(sources.values()),
        FTT_BOUNDARY: lambda: check_ftt_boundary(paths),
        ABI_CORE_PURITY: lambda: check_abi_core_purity(sources.values()),
        PORTABLE_TEMPLATE_PURITY: lambda: check_portable_template_purity(source_root, paths),
        SCHEDULE_CONFIG_PURITY: lambda: check_schedule_config_purity(source_root, paths, sources.values()),
        NO_DIRECT_DRIVER_IN_MEMORY: lambda: check_no_direct_driver_in_memory(sources.values()),
        MODULE_SLICE_BOUNDARIES: lambda: check_module_slice_boundaries(root, sources, paths),
    }
    for rule in _STRUCTURAL_RULES:
        if rule not in rules and (DEBT_RATCHET not in rules or rule not in ledger.files):
            continue
        violations, stale = apply_rule_exemptions(root, ledger, rule, checks[rule]())
        if rule in rules:
            yield from violations
        if DEBT_RATCHET in rules:
            yield from stale
    if SURFACE_CAP in rules:
        yield from check_surface(sources, paths, ledger)
    if FILE_SIZE in rules or DEBT_RATCHET in rules:
        measures = measure_sizes(root, paths)
        exemptions = size_exemptions(root, measures, ledger)
        if FILE_SIZE in rules:
            yield from check_size(measures, exemptions, ledger)
        if DEBT_RATCHET in rules:
            yield from check_ratchet(root, measures, exemptions, ledger, _STRUCTURAL_RULES)


def evaluate_lint_gate(
    repo_root: Path | None = None, *, packs: Iterable[str] = (), rules: Iterable[str] = (),
    changed_only: bool = False,
) -> dict[str, Any]:
    """Run selected rules and return a stable, JSON-ready gate receipt.

    Changed-only mode limits path-specific findings to edited paths. Ledger
    and core-surface checks always report repository-wide findings.
    """
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    selected = _selected_rules(packs, rules)
    if not (root / SOURCE_DIRECTORY).is_dir():
        findings = [Finding(SAFETY, SOURCE_DIRECTORY.as_posix(), 1, "Compiler source directory is missing")]
    else:
        changed = changed_paths(root)
        findings = sorted(set(_check(root, selected, changed)))
        if changed_only:
            findings = [
                finding for finding in findings
                if finding.rule in {SURFACE_CAP, DEBT_RATCHET} or Path(finding.path) in changed
                or finding.rule == FILE_SIZE and any(path.is_relative_to(finding.path) for path in changed)
            ]
    return {
        "schema": LINT_SCHEMA,
        "ok": not findings,
        "summary": f"{len(findings)} lint finding(s) across {len(selected)} rule(s)",
        "rules": list(selected),
        "findings": [asdict(finding) for finding in findings],
    }
