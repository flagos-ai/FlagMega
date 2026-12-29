# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative subsystem slice-boundary, mechanism-purity, and colocated-test gates."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

from flagmega.lint.core.ast_utils import docstring_nodes
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding, PythonSource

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
    SubsystemBoundaryContract(
        subsystem="lint",
        feature_slices=frozenset({
            "rules/arch", "rules/taxonomy", "rules/static", "rules/style", "rules/budgets",
        }),
        forbidden_imports={
            "core": frozenset({"rules", "cli"}),
            "rules/arch": frozenset({"rules/taxonomy", "rules/static", "rules/style", "rules/budgets", "cli"}),
            "rules/taxonomy": frozenset({"rules/arch", "rules/static", "rules/style", "rules/budgets", "cli"}),
            "rules/static": frozenset({"rules/arch", "rules/taxonomy", "rules/style", "rules/budgets", "cli"}),
            "rules/style": frozenset({"rules/arch", "rules/taxonomy", "rules/static", "rules/budgets", "cli"}),
            "rules/budgets": frozenset({"rules/arch", "rules/taxonomy", "rules/static", "rules/style", "cli"}),
            "cli": frozenset({"rules"}),
        },
        retired_compat_barrels=(
            "lint/anti_rot.py",
            "lint/architecture.py",
            "lint/budgets.py",
            "lint/cache.py",
            "lint/command.py",
            "lint/hygiene.py",
            "lint/layers.py",
            "lint/op_stubs.py",
            "lint/safety.py",
            "lint/slices.py",
            "lint/sources.py",
            "lint/static.py",
            "lint/style.py",
            "lint/taxonomy.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="optimize",
        feature_slices=frozenset({"harness", "telemetry", "publishing", "gates", "workers", "workflow"}),
        forbidden_imports={
            "core": frozenset({
                "model", "telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "harness", "render",
            }),
            "render": frozenset({
                "core", "model", "telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "harness",
            }),
            "harness": frozenset({
                "model", "telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "render",
            }),
            "model": frozenset({"telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "harness"}),
            "telemetry": frozenset({"publishing", "gates", "state", "workers", "workflow", "cli", "harness"}),
            "publishing": frozenset({"gates", "state", "workers", "workflow", "cli", "harness"}),
            "gates": frozenset({"state", "workers", "workflow", "cli", "harness"}),
            "state": frozenset({"workers", "workflow", "cli", "harness"}),
            "workers": frozenset({"workflow", "cli", "harness"}),
            "workflow": frozenset({"cli", "harness"}),
        },
        forbidden_tokens={
            "optimize/core/lease.py": ("nvidia-smi", "npu-smi"),
            "optimize/telemetry/profile/backend.py": ("torch_npu", "get_cann_version", "ASCEND_WORK_PATH"),
            "optimize/telemetry/profile/runner.py": ("qwen4",),
        },
        retired_compat_barrels=(
            "optimize/artifacts.py",
            "optimize/brief.py",
            "optimize/cli.py",
            "optimize/clock.py",
            "optimize/errors.py",
            "optimize/evidence.py",
            "optimize/figures.py",
            "optimize/gates.py",
            "optimize/generalization_gate.py",
            "optimize/hook.py",
            "optimize/jobs.py",
            "optimize/kernel_trace.py",
            "optimize/profile.py",
            "optimize/resources.py",
            "optimize/stage_ir.py",
            "optimize/state.py",
            "optimize/task.py",
            "optimize/task_validation.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="analyze",
        feature_slices=frozenset({"artifact", "ttgir", "cubin", "trace"}),
        forbidden_imports={
            "core": frozenset({"artifact", "ttgir", "cubin", "trace"}),
            "artifact": frozenset({"ttgir", "cubin", "trace"}),
            "ttgir": frozenset({"cubin", "trace"}),
            "cubin": frozenset({"ttgir", "trace"}),
            "trace": frozenset({"ttgir", "cubin"}),
        },
        forbidden_tokens={
            "analyze/core": ("cubin", "ttgir", "pdl_wait", "tma_bulk", "cuobjdump", "nvidia", "sm120"),
        },
        retired_compat_barrels=(
            "analyze/cubin.py",
            "analyze/diff.py",
            "analyze/engine.py",
            "analyze/fact_sources.py",
            "analyze/facts.py",
            "analyze/model.py",
            "analyze/report.py",
            "analyze/trace.py",
            "analyze/ttgir.py",
            "analyze/ttgir_evidence.py",
            "analyze/ttgir_parser.py",
            "analyze/packs/__init__.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="artifacts",
        feature_slices=frozenset({"expert_bank", "host_staging", "speculative", "serve"}),
        forbidden_imports={
            "core": frozenset({"readonly", "package", "expert_bank", "host_staging", "speculative", "serve"}),
            "readonly": frozenset({"package", "expert_bank", "host_staging", "speculative", "serve"}),
            "expert_bank": frozenset({"readonly", "package", "host_staging", "speculative", "serve"}),
            "host_staging": frozenset({"readonly", "package", "expert_bank", "speculative", "serve"}),
            "speculative": frozenset({"readonly", "package", "expert_bank", "host_staging", "serve"}),
            "serve": frozenset({"package", "expert_bank", "speculative"}),
            "package": frozenset({"serve", "speculative"}),
        },
        forbidden_tokens={
            "artifacts/core": ("rdata.image", "cubin", "dflash2", "nvfp4", "ggml", "spacemit"),
        },
        retired_compat_barrels=(
            "artifacts/host_q8_0.py",
            "artifacts/host_staging.py",
            "artifacts/manifest.py",
            "artifacts/materialized_source.py",
            "artifacts/module.py",
            "artifacts/multi_bucket.py",
            "artifacts/pack.py",
            "artifacts/program_sources.py",
            "artifacts/rdata.py",
            "artifacts/rdata_reader.py",
            "artifacts/rdata_writer.py",
            "artifacts/reader.py",
            "artifacts/relocate.py",
            "artifacts/serve_manifest.py",
            "artifacts/serve_package.py",
            "artifacts/source_layout.py",
            "artifacts/speculative.py",
            "artifacts/triton_source.py",
            "artifacts/verify.py",
            "artifacts/readonly_layout/__init__.py",
            "artifacts/metadata/ggml_wire.py",
            "artifacts/serve/ggml_wire.py",
            "artifacts/serving/ggml_manifest.py",
            "artifacts/sources/source_contract.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="compiler",
        feature_slices=frozenset({"ops", "models", "targets"}),
        forbidden_imports={
            "core": frozenset({"ops", "models", "targets"}),
            "ops": frozenset({"models", "targets"}),
            "models": frozenset({"targets", "ops"}),
        },
        bootstrap_exemptions={
            "compiler/core/evaluator/providers/__init__.py": frozenset({"ops"}),
            "compiler/core/passes/distributed/policy.py": frozenset({"ops"}),
            "compiler/core/passes/core/macro_lowering.py": frozenset({"ops"}),
            "compiler/core/importer/core/model.py": frozenset({"models"}),
            "compiler/core/targets/base.py": frozenset({"targets"}),
            "compiler/core/targets/plugin.py": frozenset({"ops"}),
            "compiler/core/targets/geometry.py": frozenset({"targets"}),
            "compiler/core/codegen/triton/families/selection/__init__.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/families/selection/loader.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/families/selection/workspaces.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/programs/call_render_registry.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/templates.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/templates.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/template_index.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/template_data/sections.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/bindings.py": frozenset({"ops"}),
        },
        forbidden_tokens={
            "compiler/core/passes/distributed/policy.py": (
                "nn.rms_norm", "nn.paged_attention", "nn.gated_delta_net", "nn.moe_route",
            ),
            "compiler/core/codegen/triton/lowering.py": ("_VECTORIZABLE_SEMANTIC_OPS",),
            "compiler/core/importer/core/model.py": (
                "LlamaForCausalLM", "Qwen3ForCausalLM", "Qwen4MoeForCausalLM",
                "Glm5NextForConditionalGeneration", "DFlash2DraftModel",
            ),
            "compiler/core/evaluator/providers/__init__.py": (
                "moe_primitives", "attention_rotary", "gated_delta_core",
            ),
            "compiler/core/codegen/categories.py": ("_PROGRAMMATIC_KERNEL_FAMILIES",),
            "compiler/core/codegen/cpp/bindings.py": ("qkv_parallel_linear", "dense_matmul_glu"),
            "compiler/ops/fused/codegen/triton/select.py": (
                "routed_nvfp4_mlp", "paired_glu", "quantize_nvfp4", "quantize_q8_1", "conv_epilogue",
            ),
        },
        retired_compat_barrels=(
            "compiler/core/codegen/triton/kernel_call_renderers.py",
            "compiler/driver.py",
            "compiler/options.py",
            "compiler/stages.py",
            "compiler/selection.py",
            "compiler/rules/__init__.py",
            "compiler/passes/__init__.py",
            "compiler/evaluator/__init__.py",
            "compiler/importer/__init__.py",
            "compiler/codegen/__init__.py",
            "compiler/pattern_match/__init__.py",
            "compiler/egraph/__init__.py",
            "compiler/diagnostics/__init__.py",
            "compiler/fusion/__init__.py",
            "compiler/targets/core/__init__.py",
        ),
        colocated_tests=False,
    ),
)


def _path_matches_scope(rel_posix: str, scope: str) -> bool:
    if scope.endswith(".py"):
        return rel_posix == scope
    return rel_posix == scope or rel_posix.startswith(f"{scope}/")


def _matching_forbidden(
    contract: SubsystemBoundaryContract,
    sub_rel: str,
) -> tuple[str, frozenset[str]] | None:
    """Find the most specific matching ``forbidden_imports`` entry for ``sub_rel``."""
    best_scope = ""
    best_rules: frozenset[str] | None = None
    for scope, forbidden in contract.forbidden_imports.items():
        if (sub_rel == scope or sub_rel.startswith(f"{scope}/")) and len(scope) > len(best_scope):
            best_scope = scope
            best_rules = forbidden
    if best_rules is None:
        return None
    return best_scope, best_rules


def _matches_sub_target(target_rel: str, item: str) -> bool:
    return target_rel == item or target_rel.startswith(f"{item}/")


def _check_imports(
    contract: SubsystemBoundaryContract,
    source: PythonSource,
    modules: set[str],
) -> Iterator[Finding]:
    parts = source.path.parts
    if len(parts) < 3 or parts[0] != contract.subsystem:
        return
    sub_rel = "/".join(parts[1:-1])
    matched = _matching_forbidden(contract, sub_rel)
    if matched is None:
        return
    scope, forbidden = matched
    rel_posix = source.path.as_posix()
    exempt = contract.bootstrap_exemptions.get(rel_posix, frozenset())
    prefix = f"flagmega.{contract.subsystem}."
    internal_forbidden = tuple(item for item in forbidden if "." not in item)
    external_forbidden = tuple(item for item in forbidden if "." in item)
    for edge in source.imports:
        target = edge.resolve(modules)
        if target.startswith(prefix):
            target_rel = target[len(prefix):].replace(".", "/")
            if any(_matches_sub_target(target_rel, item) for item in exempt):
                continue
            hit = next((item for item in internal_forbidden if _matches_sub_target(target_rel, item)), None)
            if hit is not None:
                kind = "feature slice" if hit in contract.feature_slices else "forbidden subpackage"
                yield source.finding(
                    MODULE_SLICE_BOUNDARIES,
                    edge.line,
                    f"{contract.subsystem}/{scope} must not import {kind} {target}",
                )
        elif any(target == item or target.startswith(f"{item}.") for item in external_forbidden):
            yield source.finding(
                MODULE_SLICE_BOUNDARIES,
                edge.line,
                f"{contract.subsystem}/{scope} must not import business schema {target}",
            )


def _check_tokens(
    contract: SubsystemBoundaryContract,
    source: PythonSource,
) -> Iterator[Finding]:
    rel_posix = source.path.as_posix()
    is_bootstrap = rel_posix in contract.bootstrap_exemptions
    tokens: list[str] = []
    for scope, scoped_tokens in contract.forbidden_tokens.items():
        if is_bootstrap and not scope.endswith(".py"):
            continue
        if _path_matches_scope(rel_posix, scope):
            tokens.extend(scoped_tokens)
    if not tokens:
        return
    docs = docstring_nodes(source.tree)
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


def run_module_slice_boundaries(ctx: LintContext) -> Iterator[Finding]:
    yield from check_module_slice_boundaries(ctx.repo_root, ctx.sources, ctx.paths)


__all__ = [
    "MODULE_SLICE_BOUNDARIES",
    "SUBSYSTEM_CONTRACTS",
    "SubsystemBoundaryContract",
    "check_module_slice_boundaries",
    "run_module_slice_boundaries",
]
