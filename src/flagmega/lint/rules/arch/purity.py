# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Core, ABI, portable template, and schedule-configuration purity rules."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from flagmega.lint.core.ast_utils import BRANCH_NODES, FUNCTION_NODES, branch_terms, name_of
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding, PythonSource, cached_findings
from flagmega.lint.core.vocab import ALLOWED_VENDORS, matches_module

CORE_PURITY = "arch/core-purity"
ABI_CORE_PURITY = "arch/abi-and-core-purity"
PORTABLE_TEMPLATE_PURITY = "arch/portable-template-purity"
SCHEDULE_CONFIG_PURITY = "arch/schedule-config-purity"

_PORTABLE_SCHEDULE_FILES = frozenset({
    Path("compiler/core/codegen/triton/cost_model.py"),
    Path("compiler/core/codegen/triton/scheduler.py"),
    Path("compiler/ops/fused/codegen/triton/select.py"),
    Path("compiler/core/codegen/triton/families/selection/fixed_tensor_tiles.py"),
    Path("compiler/core/codegen/triton/families/legacy_cost_estimates.py"),
    Path("contracts/fusion_policy.py"),
    Path("contracts/schedule_solver.py"),
    Path("contracts/schedule_heuristics.py"),
    Path("contracts/schedule_tuning.py"),
    Path("compiler/core/passes/distributed/search/independent_task_domain.py"),
    Path("compiler/core/passes/distributed/search/task_domains/dense_decode.py"),
    Path("compiler/core/passes/distributed/search/task_domains/standalone.py"),
    Path("compiler/core/passes/distributed/search/task_domains/types.py"),
    Path("compiler/ops/attention/fuse_rope.py"),
    Path("compiler/ops/fused/fuse_regions.py"),
    Path("compiler/ops/fused/fuse_egraph_regions.py"),
    Path("compiler/ops/fused/fuse_gated_blocks.py"),
    Path("compiler/ops/fused/fuse_quantized_activations.py"),
    Path("compiler/ops/fused/fuse_structured_regions.py"),
    Path("compiler/core/targets/execution_programs.py"),
    Path("compiler/core/targets/execution_program_units.py"),
})
_SCHEDULE_PLATFORM_ATTRS = frozenset({"codegen_platform", "codegen_architecture", "compute_capability"})
_SCHEDULE_PLATFORM_LITERALS = frozenset({
    "amd", "nvidia", "ascend", "iluvatar", "corex", "enflame", "hexagon", "spacemit",
    "espressif", "listenai", "hopper", "blackwell", "rdna",
    "sm89", "sm90", "sm120", "gfx1100", "gfx1151", "gfx1201", "c220", "bi_v150", "mr100", "gcu400", "nebula",
})
_CATALOG_FORBIDDEN_SCHEDULE_KEYS = frozenset({
    "tile_m", "tile_n", "tile_k", "num_warps", "compute_num_warps", "maxnreg",
})
_TILE_BINDING_KEYS = frozenset({
    "tile_m", "tile_n", "tile_k", "tile_kv", "k_tile", "block_size", "bd_out", "conv_bm", "conv_bn", "conv_bk",
})
_CORE_DIALECTS = {"builtin", "control", "shapes", "tensors", "math", "mem", "nn", "distributed", "tir"}
_HARDWARE = re.compile(r"(?<![a-z0-9])(?:sm89|sm90|sm120|gfx1100|gfx1201|c220|ascend|iluvatar|corex)(?![a-z0-9])", re.I)
_STRING_COMPOSITION = re.compile(r"""\\[0-7xuUN]|["']\s*[rRuU]?["']""")


def _backend_branch(node: ast.AST) -> Iterator[tuple[int, str]]:
    for part in branch_terms(node):
        if (isinstance(part, ast.Constant) and isinstance(part.value, str)
                and (_HARDWARE.search(part.value) or part.value.lower() in {"triton", "cpp"})):
            yield part.lineno, part.value


def _concrete_method(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = method.body
    if ast.get_docstring(method) is not None:
        body = body[1:]
    if len(body) != 1:
        return True
    statement = body[0]
    return not (
        isinstance(statement, ast.Pass)
        or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            and statement.value.value is Ellipsis)
        or (isinstance(statement, ast.Raise)
            and (name_of(statement.exc) == "NotImplementedError"
                 or isinstance(statement.exc, ast.Call) and name_of(statement.exc.func) == "NotImplementedError"))
    )


def _evaluation_dispatch(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    calls = [name_of(node.func) for node in ast.walk(method) if isinstance(node, ast.Call)]
    return sorted(calls, key=str) == [
        "EvaluationError", "evaluate_op", "get_evaluate_dispatcher", "supports_op",
    ]


def _core_declaration(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, (ast.ClassDef, *FUNCTION_NODES)):
        return node.name
    if isinstance(node, ast.arg):
        return node.arg
    if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Store):
        return name_of(node)
    return None


def _check_pure_source(source: PythonSource) -> Iterator[Finding]:
    in_ops = source.path.parts[:2] == ("ir", "ops")
    if in_ops:
        for edge in source.imports:
            if matches_module(edge.name, "torch"):
                yield source.finding(CORE_PURITY, edge.line, "PyTorch belongs in an evaluator provider")
    folded = source.text.lower()
    check_branches = (
        _HARDWARE.search(folded) or "triton" in folded or "cpp" in folded or _STRING_COMPOSITION.search(source.text)
    )
    check_evaluate = in_ops and "evaluate" in source.text
    check_literals = (
        source.path.parts[0] in {"ir", "contracts"}
        or source.path.parts[:4] == ("compiler", "core", "rewrite", "pattern_match")
    )
    if not (check_literals or check_branches or check_evaluate):
        return
    dispatch_method = None
    if source.path == Path("ir/ops/core.py"):
        dispatch_method = next(
            (method for cls in source.tree.body if isinstance(cls, ast.ClassDef) and cls.name == "OpDefinition"
             for method in cls.body if isinstance(method, ast.FunctionDef) and method.name == "evaluate"),
            None,
        )
    for node in ast.walk(source.tree):
        if check_literals:
            value = _core_declaration(node)
            if value is not None and _HARDWARE.search(value):
                yield source.finding(CORE_PURITY, node.lineno, f"Hardware-specific core declaration {value!r}")
        if check_branches and isinstance(node, BRANCH_NODES):
            for line, value in _backend_branch(node):
                yield source.finding(CORE_PURITY, line, f"Hardware or backend branch on {value!r}")
        if (check_evaluate and isinstance(node, FUNCTION_NODES) and node.name == "evaluate"
                and (node is not dispatch_method or not _evaluation_dispatch(node)) and _concrete_method(node)):
            yield source.finding(CORE_PURITY, node.lineno, "Concrete evaluate belongs in an evaluator provider")


def _is_ops_transform(path: Path) -> bool:
    """Match every operator-slice graph transform (kept in lockstep with taxonomy/transform-verb-prefix)."""
    parts = path.parts
    if parts[:2] != ("compiler", "ops") or len(parts) != 4 or path.name == "__init__.py":
        return False
    return (
        parts[2] == "fused"
        or (
            not path.name.startswith(("evaluate", "distribute"))
            and path.name not in {"qkv_head.py", "gated_delta_core.py"}
        )
    )


def check_purity(sources: Mapping[str, PythonSource], source_root: Path) -> Iterator[Finding]:
    ops_root = source_root / "ir/ops"
    if ops_root.is_dir():
        for directory in sorted(ops_root.iterdir()):
            if (
                directory.is_dir()
                and directory.name not in _CORE_DIALECTS | {"tests"}
                and any(directory.rglob("*.py"))
            ):
                path = (SOURCE_DIRECTORY / directory.relative_to(source_root)).as_posix()
                yield Finding(CORE_PURITY, path, 1, "Custom operator dialects belong under dialects/")
    scoped = (
        source for source in sources.values()
        if source.path.parts[0] in {"ir", "contracts"}
        or source.path.parts[:4] == ("compiler", "core", "rewrite", "pattern_match")
        or source.path.parts[:3] in {("compiler", "core", "passes"), ("compiler", "core", "stages.py")}
        or _is_ops_transform(source.path)
    )
    yield from cached_findings(source_root.parents[1], "core-purity", scoped, _check_pure_source, Path(__file__))


def _purity_terms(source: PythonSource) -> Iterator[tuple[int, str]]:
    yield 1, source.path.as_posix()
    docstrings = set()
    storage_defaults = set()
    for node in ast.walk(source.tree):
        if isinstance(node, (ast.Module, ast.ClassDef, *FUNCTION_NODES)) and ast.get_docstring(node) is not None:
            docstrings.add(node.body[0].value)
        if source.path.parts[0] == "io" and isinstance(node, FUNCTION_NODES) and node.name == "load_tensor":
            # The host default is part of the checkpoint storage API.
            storage_defaults.update(
                value for arg, value in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
                if arg.arg == "device" and isinstance(value, ast.Constant) and value.value == "cpu"
            )
        if node in docstrings or node in storage_defaults:
            continue
        if isinstance(node, ast.alias):
            yield node.lineno, f"{node.name} {node.asname or ''}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.lineno, node.module
        elif (value := name_of(node) or _core_declaration(node)) is not None:
            yield node.lineno, value


def check_abi_core_purity(sources: Iterable[PythonSource]) -> Iterator[Finding]:
    platforms = set(ALLOWED_VENDORS).union(*ALLOWED_VENDORS.values()) - {"common"}
    platforms.update({"corex", "esp32"})
    hardware = "|".join(map(re.escape, sorted(platforms, key=lambda name: (-len(name), name))))
    vocabulary = re.compile(
        rf"(?<![a-z0-9])(?:({hardware})(?![a-z0-9])|(qwen|llama|glm|deepseek|dflash|dreamwaq|g32_))", re.I,
    )
    for source in sources:
        if (source.path.parts[0] not in {"abi", "io", "ir", "contracts"}
                and source.path.parts[:3] not in {("compiler", "core", "passes"), ("compiler", "core", "stages.py")}
                and not _is_ops_transform(source.path)):
            continue
        own_terms: frozenset[str] = frozenset()
        if (len(source.path.parts) >= 3 and source.path.parts[:2] == ("abi", "platforms")
                and source.path.parts[2] in ALLOWED_VENDORS):
            own_vendor = source.path.parts[2]
            own_terms = frozenset({own_vendor, *(ALLOWED_VENDORS[own_vendor] - {"common"})})
        for line, text in _purity_terms(source):
            terms = {match.group().lower() for match in vocabulary.finditer(text)} - own_terms
            for term in sorted(terms):
                yield source.finding(ABI_CORE_PURITY, line, f"Core or ABI vocabulary: {term}")


def check_portable_template_purity(source_root: Path, paths: Iterable[Path]) -> Iterator[Finding]:
    vendors = set(ALLOWED_VENDORS).union(*ALLOWED_VENDORS.values()) - {"common", "cpu", "cpu_worker"}
    extra = {
        "ptx", "corex", "sm80", "sm100", "hvx", "hmx", "gfx11", "gfx12",
        "hip", "rocm", "maca", "musa", "cambricon", "mlu", "rdna",
    }
    hardware = "|".join(map(re.escape, sorted(vendors | extra, key=lambda name: (-len(name), name))))
    forbidden = re.compile(
        rf"(?<![a-z0-9])(?:{hardware}|cuda[a-z0-9_]*)(?![a-z0-9])|inline_asm|platforms/",
        re.I,
    )
    for path in paths:
        in_core_codegen = path.parts[:3] == ("compiler", "core", "codegen")
        in_ops_codegen = len(path.parts) >= 5 and path.parts[:2] == ("compiler", "ops") and path.parts[3] == "codegen"
        if (not in_core_codegen and not in_ops_codegen) or path.suffix != ".jinja" or "platforms" in path.parts:
            continue
        relative = (SOURCE_DIRECTORY / path).as_posix()
        for line_number, line in enumerate((source_root / path).read_text(encoding="utf-8").splitlines(), 1):
            terms = {match.group().lower() for match in forbidden.finditer(line)}
            for term in sorted(terms):
                yield Finding(PORTABLE_TEMPLATE_PURITY, relative, line_number, f"Portable template vocabulary: {term}")


def _check_target_toml_rules(source_root: Path, path: Path) -> Iterator[Finding]:
    from flagmega.compiler.core.targets.hardware_model import _load as load_hardware_toml
    from flagmega.contracts.fusion_policy import validate_fusion_profile
    from flagmega.contracts.schedule_solver import validate_schedule_rule
    from flagmega.contracts.schedule_tuning import find_shadowed_rules, validate_rule_extra_params

    relative = (SOURCE_DIRECTORY / path).as_posix()
    try:
        model = load_hardware_toml(source_root / path)
    except (OSError, ValueError) as error:
        yield Finding(SCHEDULE_CONFIG_PURITY, relative, 1, f"Invalid target hardware TOML: {error}")
        return
    if model.compute.max_blocks_per_unit is None:
        yield Finding(
            SCHEDULE_CONFIG_PURITY, relative, 1,
            "Target hardware TOML must declare compute.max_blocks_per_unit",
        )
    for index, rule in enumerate(model.schedule_rules):
        label = rule.variant or rule.op_kind or "rule"
        reason = validate_schedule_rule(model, rule)
        if reason is not None:
            yield Finding(
                SCHEDULE_CONFIG_PURITY, relative, 1,
                f"Infeasible schedule_rules[{index}] ({label}): {reason}",
            )
        for extra_err in validate_rule_extra_params(rule):
            yield Finding(
                SCHEDULE_CONFIG_PURITY, relative, 1,
                f"Invalid schedule_rules[{index}] ({label}): {extra_err}",
            )
        if not rule.rationale.strip():
            yield Finding(
                SCHEDULE_CONFIG_PURITY, relative, 1,
                f"Missing rationale in schedule_rules[{index}] ({label})",
            )
    for shadowed_idx, earlier_idx in find_shadowed_rules(model.schedule_rules):
        rule = model.schedule_rules[shadowed_idx]
        yield Finding(
            SCHEDULE_CONFIG_PURITY, relative, 1,
            f"Dead schedule_rules[{shadowed_idx}] ({rule.variant or rule.op_kind or 'rule'}) "
            f"is completely shadowed by schedule_rules[{earlier_idx}]",
        )
    seen_impls: set[tuple[str, str, str]] = set()
    for index, spec in enumerate(model.implementations):
        when_key = str(sorted(spec.when.items())) if spec.when else ""
        key = (spec.id, spec.family, f"{spec.variant}|{when_key}")
        if key in seen_impls:
            yield Finding(
                SCHEDULE_CONFIG_PURITY, relative, 1,
                f"Duplicate implementations[{index}] entry for ({spec.family!r}, {spec.variant!r})",
            )
        seen_impls.add(key)
        if path == Path("compiler/targets/nvidia/sm120.toml"):
            bad = sorted(_CATALOG_FORBIDDEN_SCHEDULE_KEYS & set(spec.parameters))
            if bad:
                yield Finding(
                    SCHEDULE_CONFIG_PURITY, relative, 1,
                    f"implementations[{index}] ({spec.id!r}) contains forbidden schedule keys {bad}; "
                    "move them to [[schedule_rules]]",
                )
    for error in validate_fusion_profile(model):
        yield Finding(SCHEDULE_CONFIG_PURITY, relative, 1, f"Invalid {error}")


def _is_ops_triton_source(parts: tuple[str, ...]) -> bool:
    return (
        len(parts) >= 6
        and parts[:2] == ("compiler", "ops")
        and parts[3:5] == ("codegen", "triton")
        and "platforms" not in parts
    )


def _is_portable_schedule_source(path: Path) -> bool:
    if path in _PORTABLE_SCHEDULE_FILES:
        return True
    parts = path.parts
    if parts[:5] == ("compiler", "core", "codegen", "triton", "families") and "platforms" not in parts:
        return True
    return _is_ops_triton_source(parts)


def _has_large_int_literal(node: ast.AST) -> bool:
    return any(isinstance(p, ast.Constant) and type(p.value) is int and p.value >= 16 for p in ast.walk(node))


def _is_hardcoded_tile_clamp(value: ast.AST) -> bool:
    return (
        isinstance(value, ast.Call)
        and name_of(value.func) == "min"
        and any(isinstance(arg, ast.Constant) and type(arg.value) is int and arg.value >= 16 for arg in value.args)
    )


def _check_binding_schedule_hardcodes(source: PythonSource, rule: str) -> Iterator[Finding]:
    """Forbid hardcoded shape-threshold tile/schedule choices in Triton family bindings."""
    parts = source.path.parts
    in_core_families = parts[:5] == ("compiler", "core", "codegen", "triton", "families") and "platforms" not in parts
    in_ops_triton = _is_ops_triton_source(parts)
    if not in_core_families and not in_ops_triton:
        return
    if source.path.name == "legacy_cost_estimates.py":
        return
    in_bindings = "bindings" in parts
    if in_core_families and not in_bindings and len(parts) != 6:
        return
    if in_ops_triton and not in_bindings and len(parts) != 6:
        return
    for fn in ast.walk(source.tree):
        if not isinstance(fn, FUNCTION_NODES):
            continue
        is_binding_fn = in_bindings or fn.name.endswith("_call")
        if not is_binding_fn and fn.name != "propose":
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Constant) and node.value == "corex_dynamic":
                yield source.finding(
                    rule, node.lineno,
                    "Vendor-prefixed flag 'corex_dynamic' is forbidden; use 'dynamic_active_prefix'",
                )
            if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Compare) and _has_large_int_literal(node.test):
                yield source.finding(
                    rule, node.lineno,
                    "Hardcoded shape-threshold tile/schedule choice in Python binding; "
                    "declare in target/portable TOML rules or policy_thresholds instead",
                )
            if not is_binding_fn:
                continue
            if isinstance(node, ast.Assign) and _is_hardcoded_tile_clamp(node.value):
                names = {t.id for t in node.targets if isinstance(t, ast.Name)}
                if names & _TILE_BINDING_KEYS:
                    yield source.finding(
                        rule, node.lineno,
                        "Hardcoded literal tile clamp in binding; read tile bound from TOML parameters",
                    )
            elif isinstance(node, ast.Dict):
                for key, val in zip(node.keys, node.values, strict=False):
                    if (isinstance(key, ast.Constant) and key.value in _TILE_BINDING_KEYS
                            and _is_hardcoded_tile_clamp(val)):
                        yield source.finding(
                            rule, val.lineno,
                            f"Hardcoded literal tile clamp for {key.value!r} in binding; "
                            "read tile bound from TOML parameters",
                        )


def _check_op_platform_toml(source_root: Path, path: Path) -> Iterator[Finding]:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    relative = (SOURCE_DIRECTORY / path).as_posix()
    try:
        doc = tomllib.loads((source_root / path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        yield Finding(SCHEDULE_CONFIG_PURITY, relative, 1, f"Invalid op-platform TOML: {error}")
        return
    extra = sorted(set(doc) - {"implementations", "schedule_rules", "fusion_rules"})
    if extra:
        yield Finding(
            SCHEDULE_CONFIG_PURITY, relative, 1,
            f"Op-platform TOML may only declare implementations/schedule_rules/fusion_rules, not {extra}",
        )


def check_schedule_config_purity(
    source_root: Path, paths: Iterable[Path], sources: Iterable[PythonSource],
) -> Iterator[Finding]:
    """Validate target hardware TOML schedule/fusion/implementation rules and keep portable code vendor-free."""
    for path in paths:
        if path.parts[:2] == ("compiler", "targets") and len(path.parts) == 4 and path.suffix == ".toml":
            yield from _check_target_toml_rules(source_root, path)
        elif (
            len(path.parts) == 7
            and path.parts[:2] == ("compiler", "ops")
            and path.parts[3:5] == ("codegen", "platforms")
            and path.suffix == ".toml"
        ):
            yield from _check_op_platform_toml(source_root, path)

    for source in sources:
        if source.path == Path("compiler/core/codegen/triton/implementation.py"):
            for node in source.tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "TritonImplementationModel":
                    for member in node.body:
                        if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name) and (
                            member.target.id == "preferences"
                        ):
                            yield source.finding(
                                SCHEDULE_CONFIG_PURITY, member.lineno,
                                "TritonImplementationModel must not hold two-phase preferences; "
                                "use single-stage schedule_rules / cost_model / priority",
                            )
        if not _is_portable_schedule_source(source.path):
            continue
        yield from _check_binding_schedule_hardcodes(source, SCHEDULE_CONFIG_PURITY)
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Attribute) and node.attr in _SCHEDULE_PLATFORM_ATTRS:
                yield source.finding(
                    SCHEDULE_CONFIG_PURITY, node.lineno,
                    f"Portable schedule/cost code must read HardwareModel/TOML instead of {node.attr!r}",
                )
            elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                  and node.value in _SCHEDULE_PLATFORM_ATTRS):
                yield source.finding(
                    SCHEDULE_CONFIG_PURITY, node.lineno,
                    f"Portable schedule/cost code must read HardwareModel/TOML instead of {node.value!r}",
                )
            elif isinstance(node, (*BRANCH_NODES, ast.Compare)):
                terms = branch_terms(node) if isinstance(node, BRANCH_NODES) else ast.walk(node)
                for part in terms:
                    if (isinstance(part, ast.Constant) and isinstance(part.value, str)
                            and part.value.lower() in _SCHEDULE_PLATFORM_LITERALS):
                        yield source.finding(
                            SCHEDULE_CONFIG_PURITY, part.lineno,
                            f"Hardcoded platform branch {part.value!r} belongs in targets/<vendor>/<arch>.toml",
                        )


def run_core_purity(ctx: LintContext) -> Iterator[Finding]:
    yield from check_purity(ctx.sources, ctx.source_root)


def run_abi_core_purity(ctx: LintContext) -> Iterator[Finding]:
    yield from check_abi_core_purity(ctx.sources.values())


def run_portable_template_purity(ctx: LintContext) -> Iterator[Finding]:
    yield from check_portable_template_purity(ctx.source_root, ctx.paths)


def run_schedule_config_purity(ctx: LintContext) -> Iterator[Finding]:
    yield from check_schedule_config_purity(ctx.source_root, ctx.paths, ctx.sources.values())


__all__ = [
    "ABI_CORE_PURITY",
    "CORE_PURITY",
    "PORTABLE_TEMPLATE_PURITY",
    "SCHEDULE_CONFIG_PURITY",
    "check_abi_core_purity",
    "check_portable_template_purity",
    "check_purity",
    "check_schedule_config_purity",
    "run_abi_core_purity",
    "run_core_purity",
    "run_portable_template_purity",
    "run_schedule_config_purity",
]
