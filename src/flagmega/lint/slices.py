# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative subsystem slice-boundary, mechanism-purity, and colocated-test gates."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource

MODULE_SLICE_BOUNDARIES = "arch/module-slice-boundaries"


@dataclass(frozen=True)
class SubsystemBoundaryContract:
    """Anti-rot architectural boundary contract for one top-level FlagMega subsystem.

    New subsystems opt in progressively by adding one declarative entry to
    ``SUBSYSTEM_CONTRACTS`` as their vertical slices and colocated tests land.
    """

    subsystem: str
    feature_slices: frozenset[str] = frozenset()
    forbidden_imports: Mapping[str, frozenset[str]] = field(default_factory=dict)
    bootstrap_exemptions: Mapping[str, frozenset[str]] = field(default_factory=dict)
    forbidden_tokens: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    forbidden_file_patterns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    retired_compat_barrels: tuple[str, ...] = ()
    colocated_tests: bool = False


SUBSYSTEM_CONTRACTS: tuple[SubsystemBoundaryContract, ...] = (
    SubsystemBoundaryContract(
        subsystem="runtime",
        feature_slices=frozenset({"offload", "host_staged", "pipelines"}),
        forbidden_imports={
            "hal": frozenset({"programs", "entries", "memory", "states", "host_staged", "offload", "pipelines"}),
            "core": frozenset({"entries", "host_staged", "offload", "pipelines"}),
            "memory": frozenset({"entries", "programs", "states", "host_staged", "offload", "pipelines"}),
            "states": frozenset({"entries", "programs", "backends", "host_staged", "offload", "pipelines"}),
            "profiling": frozenset({"entries", "programs", "host_staged", "offload", "pipelines"}),
            "programs": frozenset({
                "entries", "host_staged", "offload", "pipelines",
                "flagmega.ir.schemas.states.speculative_verify",
            }),
            "entries": frozenset({"host_staged", "offload", "pipelines"}),
            "backends": frozenset({"host_staged", "offload", "pipelines"}),
        },
        bootstrap_exemptions={
            "runtime/core/registry.py": frozenset({"host_staged"}),
            "runtime/programs/extension.py": frozenset({"offload"}),
            "runtime/entries/entry_selection.py": frozenset({"host_staged", "offload"}),
            "runtime/backends/triton/runtime.py": frozenset({"offload"}),
        },
        forbidden_tokens={
            "runtime/hal": ("nn.gated_delta_net",),
            "runtime/programs": ("expert_bank", "nvfp4", "dflash2", "speculative_verify"),
            "runtime/core/loader.py": (
                "host_staged", "HostStaged", "VerifiedCppProgramBundle", "VerifiedMultiBucketPackage",
            ),
        },
        forbidden_file_patterns={
            "runtime/hal": ("pipeline*.py",),
        },
        retired_compat_barrels=(
            "runtime/core/module.py",
            "runtime/backends/cpp/module.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="serving",
        feature_slices=frozenset({"speculative", "providers"}),
        forbidden_imports={
            "core": frozenset({
                "engine", "backends", "registry", "lifecycle", "transport", "speculative", "providers",
            }),
            "engine": frozenset({"backends", "registry", "lifecycle", "transport", "speculative", "providers"}),
            "backends": frozenset({"registry", "lifecycle", "transport", "speculative", "providers"}),
            "registry": frozenset({"lifecycle", "transport", "speculative", "providers"}),
            "lifecycle": frozenset({"transport", "speculative", "providers"}),
            "transport": frozenset({"providers"}),
        },
        bootstrap_exemptions={
            "serving/core/providers.py": frozenset({"providers"}),
            "serving/core/speculative_registry.py": frozenset({"speculative"}),
        },
        forbidden_tokens={
            "serving/backends": ("dflash2", "hexagon_ggml", "arm_ggml"),
            "serving/engine": ("dflash2", "hexagon_ggml", "arm_ggml"),
            "serving/lifecycle": ("hexagon_ggml", "arm_ggml", "HexagonGgmlServerSession", "ArmGgmlSession"),
            "serving/registry/store.py": ("arm_ggml", "hexagon_ggml"),
            "serving/registry/publish.py": ("hexagon_ggml", "has_dflash2_verify"),
            "serving/registry/hub/download.py": ("hexagon_ggml", "arm_ggml"),
            "serving/transport/chat_cli.py": ("HexagonPipelineBackend",),
        },
        retired_compat_barrels=(
            "serving/hexagon_ggml.py",
            "serving/hexagon_backend.py",
            "serving/hardware.py",
            "serving/hub.py",
            "serving/backend.py",
            "serving/engine.py",
            "serving/manager.py",
            "serving/store.py",
        ),
        colocated_tests=True,
    ),
)


def _docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    docs: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(
                first.value.value, str,
            ):
                docs.add(first.value)
    return docs


def _path_matches_scope(rel_posix: str, scope: str) -> bool:
    if scope.endswith(".py"):
        return rel_posix == scope
    return rel_posix == scope or rel_posix.startswith(f"{scope}/")


def _check_imports(
    contract: SubsystemBoundaryContract,
    source: PythonSource,
    modules: set[str],
) -> Iterator[Finding]:
    parts = source.path.parts
    if len(parts) < 2 or parts[0] != contract.subsystem:
        return
    subpackage = parts[1]
    forbidden = contract.forbidden_imports.get(subpackage)
    if not forbidden:
        return
    rel_posix = source.path.as_posix()
    exempt = contract.bootstrap_exemptions.get(rel_posix, frozenset())
    prefix = f"flagmega.{contract.subsystem}."
    for edge in source.imports:
        target = edge.resolve(modules)
        if target.startswith(prefix):
            target_sub = target[len(prefix):].split(".", 1)[0]
            if target_sub in forbidden and target_sub not in exempt:
                kind = "feature slice" if target_sub in contract.feature_slices else "forbidden subpackage"
                yield source.finding(
                    MODULE_SLICE_BOUNDARIES,
                    edge.line,
                    f"{contract.subsystem}/{subpackage} must not import {kind} {target}",
                )
        elif any(target == item or target.startswith(f"{item}.") for item in forbidden if "." in item):
            yield source.finding(
                MODULE_SLICE_BOUNDARIES,
                edge.line,
                f"{contract.subsystem}/{subpackage} must not import business schema {target}",
            )


def _check_tokens(
    contract: SubsystemBoundaryContract,
    source: PythonSource,
) -> Iterator[Finding]:
    rel_posix = source.path.as_posix()
    if rel_posix in contract.bootstrap_exemptions:
        return
    tokens: list[str] = []
    for scope, scoped_tokens in contract.forbidden_tokens.items():
        if _path_matches_scope(rel_posix, scope):
            tokens.extend(scoped_tokens)
    if not tokens:
        return
    docs = _docstring_nodes(source.tree)
    reported: set[tuple[int, str]] = set()
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs:
            value = node.value
        elif isinstance(node, ast.Name):
            value = node.id
        elif isinstance(node, ast.Attribute):
            value = node.attr
        else:
            continue
        for token in tokens:
            if token in value:
                key = (node.lineno, token)
                if key not in reported:
                    reported.add(key)
                    yield source.finding(
                        MODULE_SLICE_BOUNDARIES,
                        node.lineno,
                        f"Generic core {rel_posix} must not hardcode business/model token {token!r}",
                    )


def check_module_slice_boundaries(
    repo_root: Path,
    sources: Mapping[str, PythonSource],
    paths: tuple[Path, ...],
) -> Iterator[Finding]:
    """Enforce declarative core/slice DAG, purity, barrel, and colocated-test contracts."""
    modules = set(sources)
    source_root = repo_root / SOURCE_DIRECTORY
    for contract in SUBSYSTEM_CONTRACTS:
        for barrel in contract.retired_compat_barrels:
            if (source_root / barrel).is_file():
                yield Finding(
                    MODULE_SLICE_BOUNDARIES,
                    (SOURCE_DIRECTORY / barrel).as_posix(),
                    1,
                    f"Retired compatibility forwarding barrel {barrel} must not be reintroduced",
                )
        if contract.colocated_tests:
            flat_tests = repo_root / "tests" / contract.subsystem
            if flat_tests.is_dir() and any(
                child.is_file() and child.suffix == ".py" for child in flat_tests.rglob("*.py")
            ):
                yield Finding(
                    MODULE_SLICE_BOUNDARIES,
                    f"tests/{contract.subsystem}",
                    1,
                    f"Place {contract.subsystem} unit tests under src/flagmega/{contract.subsystem}/<module>/tests/, "
                    f"not flat tests/{contract.subsystem}/",
                )
        for path in paths:
            rel_posix = path.as_posix()
            for scope, patterns in contract.forbidden_file_patterns.items():
                if _path_matches_scope(rel_posix, scope) and any(
                    fnmatchcase(path.name, pattern) for pattern in patterns
                ):
                    yield Finding(
                        MODULE_SLICE_BOUNDARIES,
                        (SOURCE_DIRECTORY / path).as_posix(),
                        1,
                        f"High-level module {path.name!r} does not belong under {scope}/",
                    )
        for source in sources.values():
            if source.path.parts[0] != contract.subsystem:
                continue
            yield from _check_imports(contract, source, modules)
            yield from _check_tokens(contract, source)


__all__ = [
    "MODULE_SLICE_BOUNDARIES",
    "SUBSYSTEM_CONTRACTS",
    "SubsystemBoundaryContract",
    "check_module_slice_boundaries",
]
