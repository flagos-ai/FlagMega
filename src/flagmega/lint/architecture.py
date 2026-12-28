# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Purity and plugin checks that go beyond import direction."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from flagmega.lint.layers import classify_module, matches_module
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, cached_findings

CORE_PURITY = "arch/core-purity"
ABI_CORE_PURITY = "arch/abi-and-core-purity"
PORTABLE_TEMPLATE_PURITY = "arch/portable-template-purity"
SCHEDULE_CONFIG_PURITY = "arch/schedule-config-purity"
NO_DIRECT_DRIVER_IN_MEMORY = "arch/no-direct-driver-in-memory"
PLUGIN_ISOLATION = "arch/plugin-isolation"
RUNTIME_ISOLATION = "arch/runtime-isolation"

_PORTABLE_SCHEDULE_FILES = frozenset({
    Path("codegen/triton/cost_model.py"),
    Path("codegen/triton/scheduler.py"),
    Path("codegen/triton/families/fused_blocks.py"),
    Path("codegen/triton/families/fixed_tensor_tiles.py"),
    Path("codegen/triton/families/legacy_cost_estimates.py"),
    Path("contracts/fusion_policy.py"),
    Path("contracts/schedule_solver.py"),
    Path("contracts/schedule_heuristics.py"),
    Path("contracts/schedule_tuning.py"),
    Path("passes/distributed/search/independent_task_domain.py"),
    Path("passes/distributed/search/task_domains/dense_decode.py"),
    Path("passes/distributed/search/task_domains/standalone.py"),
    Path("passes/distributed/search/task_domains/types.py"),
    Path("passes/graph/attention/fuse_rope.py"),
    Path("passes/graph/tensor/fuse_regions.py"),
    Path("rules/neutral/fusion/fuse_egraph_regions.py"),
    Path("rules/neutral/fusion/fuse_gated_blocks.py"),
    Path("rules/neutral/fusion/fuse_quantized_activations.py"),
    Path("rules/neutral/fusion/fuse_structured_regions.py"),
    Path("targets/core/execution_programs.py"),
    Path("targets/core/execution_program_units.py"),
})
_SCHEDULE_PLATFORM_ATTRS = frozenset({"codegen_platform", "codegen_architecture", "compute_capability"})
_SCHEDULE_PLATFORM_LITERALS = frozenset({
    "amd", "nvidia", "ascend", "iluvatar", "corex", "enflame", "hexagon", "spacemit",
    "espressif", "hopper", "blackwell", "rdna",
    "sm89", "sm90", "sm120", "gfx1100", "gfx1151", "gfx1201", "c220", "bi_v150", "mr100", "gcu400",
})

_CORE_DIALECTS = {"builtin", "control", "shapes", "tensors", "math", "mem", "nn", "distributed", "tir"}
_HARDWARE = re.compile(r"(?<![a-z0-9])(?:sm89|sm90|sm120|gfx1100|gfx1201|c220|ascend|iluvatar|corex)(?![a-z0-9])", re.I)
_STRING_COMPOSITION = re.compile(r"""\\[0-7xuUN]|["']\s*[rRuU]?["']""")
_OTHER_HAL = re.compile(r"(?<![a-z0-9])(?:ascend|amd|gfx[0-9]*)(?![a-z0-9])", re.I)
_BRANCHES = (ast.If, ast.IfExp, ast.While, ast.Assert, ast.comprehension, ast.match_case)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def name_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _branch_terms(node: ast.AST) -> Iterator[ast.AST]:
    if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
        yield from ast.walk(node.test)
    elif isinstance(node, ast.comprehension):
        for test in node.ifs:
            yield from ast.walk(test)
    elif isinstance(node, ast.match_case):
        yield from ast.walk(node.pattern)
        if node.guard is not None:
            yield from ast.walk(node.guard)


def _backend_branch(node: ast.AST) -> Iterator[tuple[int, str]]:
    for part in _branch_terms(node):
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


def check_purity(sources: Mapping[str, PythonSource], source_root: Path) -> Iterator[Finding]:
    ops_root = source_root / "ir/ops"
    if ops_root.is_dir():
        for directory in sorted(ops_root.iterdir()):
            if directory.is_dir() and directory.name not in _CORE_DIALECTS and any(directory.rglob("*.py")):
                path = (SOURCE_DIRECTORY / directory.relative_to(source_root)).as_posix()
                yield Finding(CORE_PURITY, path, 1, "Custom operator dialects belong under dialects/")
    scoped = (source for source in sources.values()
              if source.path.parts[0] in {"ir", "pattern_match", "contracts", "passes", "stages.py"})
    yield from cached_findings(source_root.parents[1], "core-purity", scoped, _check_pure_source, Path(__file__))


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
        source.path.parts[0] in {"ir", "contracts", "pattern_match"}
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
        if check_branches and isinstance(node, _BRANCHES):
            for line, value in _backend_branch(node):
                yield source.finding(CORE_PURITY, line, f"Hardware or backend branch on {value!r}")
        if (check_evaluate and isinstance(node, _FUNCTIONS) and node.name == "evaluate"
                and (node is not dispatch_method or not _evaluation_dispatch(node)) and _concrete_method(node)):
            yield source.finding(CORE_PURITY, node.lineno, "Concrete evaluate belongs in an evaluator provider")


def _core_declaration(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, (ast.ClassDef, *_FUNCTIONS)):
        return node.name
    if isinstance(node, ast.arg):
        return node.arg
    if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Store):
        return name_of(node)
    return None


def check_abi_core_purity(sources: Iterable[PythonSource]) -> Iterator[Finding]:
    from flagmega.lint.taxonomy import _ALLOWED_VENDORS

    platforms = set(_ALLOWED_VENDORS).union(*_ALLOWED_VENDORS.values()) - {"common"}
    platforms.update({"corex", "esp32"})
    hardware = "|".join(map(re.escape, sorted(platforms, key=lambda name: (-len(name), name))))
    vocabulary = re.compile(
        rf"(?<![a-z0-9])(?:({hardware})(?![a-z0-9])|(qwen|llama|glm|deepseek|dflash|dreamwaq|g32_))", re.I,
    )
    for source in sources:
        if source.path.parts[0] not in {"abi", "io", "ir", "contracts", "passes", "stages.py"}:
            continue
        for line, text in _purity_terms(source):
            terms = {match.group().lower() for match in vocabulary.finditer(text)}
            for term in sorted(terms):
                yield source.finding(ABI_CORE_PURITY, line, f"Core or ABI vocabulary: {term}")


def check_portable_template_purity(source_root: Path, paths: Iterable[Path]) -> Iterator[Finding]:
    from flagmega.lint.taxonomy import _ALLOWED_VENDORS

    vendors = set(_ALLOWED_VENDORS).union(*_ALLOWED_VENDORS.values()) - {"common", "cpu", "cpu_worker"}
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
        if path.parts[0] != "codegen" or path.suffix != ".jinja" or "platforms" in path.parts:
            continue
        relative = (SOURCE_DIRECTORY / path).as_posix()
        for line_number, line in enumerate((source_root / path).read_text(encoding="utf-8").splitlines(), 1):
            terms = {match.group().lower() for match in forbidden.finditer(line)}
            for term in sorted(terms):
                yield Finding(PORTABLE_TEMPLATE_PURITY, relative, line_number, f"Portable template vocabulary: {term}")


def _check_target_toml_rules(source_root: Path, path: Path) -> Iterator[Finding]:
    from flagmega.contracts.fusion_policy import validate_fusion_profile
    from flagmega.contracts.schedule_solver import validate_schedule_rule
    from flagmega.contracts.schedule_tuning import find_shadowed_rules, validate_rule_extra_params
    from flagmega.targets.core.hardware_model import _load as load_hardware_toml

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
        if path == Path("targets/nvidia/sm120.toml"):
            bad = sorted(_CATALOG_FORBIDDEN_SCHEDULE_KEYS & set(spec.parameters))
            if bad:
                yield Finding(
                    SCHEDULE_CONFIG_PURITY, relative, 1,
                    f"implementations[{index}] ({spec.id!r}) contains forbidden schedule keys {bad}; "
                    "move them to [[schedule_rules]]",
                )
    for error in validate_fusion_profile(model):
        yield Finding(SCHEDULE_CONFIG_PURITY, relative, 1, f"Invalid {error}")


def _is_portable_schedule_source(path: Path) -> bool:
    if path in _PORTABLE_SCHEDULE_FILES:
        return True
    parts = path.parts
    return parts[:3] == ("codegen", "triton", "families") and "platforms" not in parts


_CATALOG_FORBIDDEN_SCHEDULE_KEYS = frozenset({
    "tile_m", "tile_n", "tile_k", "num_warps", "compute_num_warps", "maxnreg",
})


def check_schedule_config_purity(
    source_root: Path, paths: Iterable[Path], sources: Iterable[PythonSource],
) -> Iterator[Finding]:
    """Validate target hardware TOML schedule/fusion/implementation rules and keep portable code vendor-free."""
    for path in paths:
        if path.parts[0] == "targets" and len(path.parts) == 3 and path.suffix == ".toml":
            yield from _check_target_toml_rules(source_root, path)

    for source in sources:
        if source.path == Path("codegen/triton/implementation.py"):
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
        from flagmega.lint.anti_rot import check_binding_schedule_hardcodes

        yield from check_binding_schedule_hardcodes(source, SCHEDULE_CONFIG_PURITY)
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
            elif isinstance(node, (*_BRANCHES, ast.Compare)):
                terms = _branch_terms(node) if isinstance(node, _BRANCHES) else ast.walk(node)
                for part in terms:
                    if (isinstance(part, ast.Constant) and isinstance(part.value, str)
                            and part.value.lower() in _SCHEDULE_PLATFORM_LITERALS):
                        yield source.finding(
                            SCHEDULE_CONFIG_PURITY, part.lineno,
                            f"Hardcoded platform branch {part.value!r} belongs in targets/<vendor>/<arch>.toml",
                        )


def _purity_terms(source: PythonSource) -> Iterator[tuple[int, str]]:
    yield 1, source.path.as_posix()
    docstrings = set()
    storage_defaults = set()
    for node in ast.walk(source.tree):
        if isinstance(node, (ast.Module, ast.ClassDef, *_FUNCTIONS)) and ast.get_docstring(node) is not None:
            docstrings.add(node.body[0].value)
        if source.path.parts[0] == "io" and isinstance(node, _FUNCTIONS) and node.name == "load_tensor":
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


def _evaluation_dispatch(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    calls = [name_of(node.func) for node in ast.walk(method) if isinstance(node, ast.Call)]
    return sorted(calls, key=str) == [
        "EvaluationError", "evaluate_op", "get_evaluate_dispatcher", "supports_op",
    ]


def check_plugins(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    for source in sources.values():
        root = source.path.parts[0]
        for edge in source.imports:
            target = edge.name
            forbidden = (
                root == "codegen" and source.path.parts[1] not in {"triton", "cpp"}
                and any(matches_module(target, prefix)
                        for prefix in ("flagmega.codegen.triton", "flagmega.codegen.cpp"))
                or root == "targets" and matches_module(target, "flagmega.codegen")
                or root == "codegen" and matches_module(target, "flagmega.targets")
                or root == "artifacts" and any(matches_module(target, prefix) for prefix in (
                    "flagmega.codegen.triton", "flagmega.codegen.cpp", "flagmega.importer",
                ))
            )
            if forbidden:
                yield source.finding(PLUGIN_ISOLATION, edge.line, f"Plugin cross-import {target}")
        if source.module == "flagmega.contracts.target":
            for node in source.tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "Target":
                    for member in node.body:
                        if _declares_member(member, "triton_implementation_model"):
                            yield source.finding(PLUGIN_ISOLATION, member.lineno, "Target must be backend-neutral")
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Call) and _legacy_target_call(source.module, node):
                yield source.finding(PLUGIN_ISOLATION, node.lineno, "Use the target build context")


def _declares_member(node: ast.stmt, name: str) -> bool:
    if isinstance(node, _FUNCTIONS):
        return node.name == name
    if isinstance(node, ast.AnnAssign):
        return name_of(node.target) == name
    return isinstance(node, ast.Assign) and any(name_of(target) == name for target in node.targets)


def _legacy_target_call(module: str, node: ast.Call) -> bool:
    if isinstance(node.func, ast.Attribute) and node.func.attr == "for_module":
        return True
    return module == "flagmega.compiler" and (
        name_of(node.func) in {"copy", "deepcopy"}
        and any(
            name_of(value) == "get_target" or isinstance(value, ast.Call) and name_of(value.func) == "get_target"
            for value in (*node.args, *(kw.value for kw in node.keywords))
        )
    )


def check_runtime(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    modules = set(sources)
    for source in sources.values():
        if source.path.parts[0] != "runtime":
            continue
        for edge in source.imports:
            target = edge.resolve(modules)
            if not matches_module(target, "flagmega"):
                continue
            try:
                layer, domain = classify_module(target)
            except AssertionError:
                continue  # The layer rule reports unclassified imports.
            if layer in {"L3", "L6"} or domain in {
                "codegen", "codegen.cpp", "codegen.triton", "targets", "importer", "rules", "egraph", "evaluator",
            }:
                yield source.finding(RUNTIME_ISOLATION, edge.line, f"Runtime imports compiler module {target}")
        yield from _runtime_structure(source)


def _runtime_structure(source: PythonSource) -> Iterator[Finding]:
    backend = {
        Path("runtime/backends/triton/runtime.py"): "TritonCallGraphRuntime",
        Path("runtime/backends/cpp/runtime.py"): "CppCallGraphRuntime",
    }
    if name := backend.get(source.path):
        bases = [tuple(name_of(base) for base in node.bases) for node in source.tree.body
                 if isinstance(node, ast.ClassDef) and node.name == name]
        if bases != [("BaseCallGraphRuntime",)]:
            yield source.finding(RUNTIME_ISOLATION, 1, f"{name} must directly subclass BaseCallGraphRuntime")
    if source.path.parts[:3] == ("runtime", "hal", "nvidia"):
        for edge in source.imports:
            if _OTHER_HAL.search(edge.name):
                yield source.finding(RUNTIME_ISOLATION, edge.line, f"Non-NVIDIA import in NVIDIA HAL: {edge.name}")
        for node in ast.walk(source.tree):
            value = node.value if isinstance(node, ast.Constant) else name_of(node)
            if isinstance(value, str) and _OTHER_HAL.search(value):
                yield source.finding(RUNTIME_ISOLATION, node.lineno, f"Non-NVIDIA logic in NVIDIA HAL: {value!r}")
    if source.path == Path("runtime/core/loader.py"):
        from flagmega.lint.safety import environment_mutations

        for line in environment_mutations(source.tree):
            yield source.finding(RUNTIME_ISOLATION, line, "The loader must leave process environment to the HAL")


_FORBIDDEN_MEMORY_DRIVER_LIBS = (
    "libcuda", "libcudart", "libamdhip", "libascendcl", "libc.so",
)


def check_no_direct_driver_in_memory(sources: Iterable[PythonSource]) -> Iterator[Finding]:
    """Forbid raw OS/vendor CDLL calls inside runtime/{memory,offload}/**; route through HostHal/DeviceHal."""
    for source in sources:
        if source.path.parts[:2] not in {("runtime", "memory"), ("runtime", "offload")}:
            continue
        for node in ast.walk(source.tree):
            if not isinstance(node, ast.Call):
                continue
            callee = name_of(node.func)
            if callee not in {"CDLL", "ctypes.CDLL"}:
                continue
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Constant) and first.value is None:
                yield source.finding(
                    NO_DIRECT_DRIVER_IN_MEMORY, node.lineno,
                    f"Direct ctypes.CDLL(None) belongs in runtime/hal/host/, not {'/'.join(source.path.parts[:2])}/",
                )
            elif isinstance(first, ast.Constant) and isinstance(first.value, str):
                lower = first.value.lower()
                if any(token in lower for token in _FORBIDDEN_MEMORY_DRIVER_LIBS):
                    area = "/".join(source.path.parts[:2])
                    yield source.finding(
                        NO_DIRECT_DRIVER_IN_MEMORY, node.lineno,
                        f"Direct ctypes.CDLL({first.value!r}) belongs in runtime/hal/, not {area}/",
                    )
