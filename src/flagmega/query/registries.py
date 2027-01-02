# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static projections of the built-in target and stage registries."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from graphlib import TopologicalSorter
from itertools import pairwise
from pathlib import Path

from flagmega.lint.core.sources import FTT_DIRECTORY, SOURCE_DIRECTORY
from flagmega.lint.core.vocab import ALLOWED_VENDORS, NATIVE_SUFFIXES, matches_module
from flagmega.query.graph import CodebaseGraph, ModuleInfo, module_bindings
from flagmega.query.schedule import hardware_profile_for as _hardware_profile_for
from flagmega.query.schedule import query_fusion as query_fusion
from flagmega.query.schedule import query_schedule as query_schedule

_STAGE_MODULE = "flagmega.compiler.core.stages"
_TARGET_MODULE = "flagmega.compiler.targets"


def read_tree(repo_root: Path, path: str) -> ast.Module:
    return ast.parse((repo_root / path).read_text(encoding="utf-8"), filename=path)


def declaration(nodes: list[ast.stmt], name: str) -> ast.expr | None:
    for node in nodes:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
    return None


def literal(node: ast.expr | None, default=None):
    try:
        return ast.literal_eval(node) if node is not None else default
    except (ValueError, TypeError):
        return default


def source_mention(root: Path, path: str, pattern: re.Pattern) -> dict | None:
    content = (root / path).read_text(encoding="utf-8")
    match = pattern.search(content)
    if match or pattern.search(path):
        return {"path": path, "line": content.count("\n", 0, match.start()) + 1 if match else 1}
    return None


def related_tests(root: Path, pattern: re.Pattern) -> list[dict]:
    test_files = [
        *sorted((root / "tests").rglob("test_*.py")),
        *sorted(
            path for path in (root / SOURCE_DIRECTORY).rglob("test_*.py")
            if "tests" in path.relative_to(root / SOURCE_DIRECTORY).parts
        ),
    ]
    return [hit for path in test_files
            if (hit := source_mention(root, path.relative_to(root).as_posix(), pattern))]


def _is_registered_target_class(node: ast.ClassDef) -> bool:
    for decorator in node.decorator_list:
        expr = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = expr.id if isinstance(expr, ast.Name) else (expr.attr if isinstance(expr, ast.Attribute) else None)
        if name == "register_builtin_target":
            return True
    return False


def _targets(graph: CodebaseGraph, root: Path) -> dict[str, dict]:
    records = {}
    prefix = f"{_TARGET_MODULE}."
    for module in graph.modules.values():
        if not module.module.startswith(prefix) or not module.module.endswith(".target"):
            continue
        rel = Path(module.path).relative_to(SOURCE_DIRECTORY).parts
        if len(rel) != 5 or rel[:2] != ("compiler", "targets"):
            continue
        _, _, vendor, architecture, _ = rel
        for node in read_tree(root, module.path).body:
            if not isinstance(node, ast.ClassDef) or not _is_registered_target_class(node):
                continue
            name = literal(declaration(node.body, "name"))
            if isinstance(name, str):
                records[name] = {
                    "name": name, "class": node.name, "module": module.module,
                    "path": module.path, "line": node.lineno,
                    "vendor": vendor, "arch": architecture,
                    "policy_version": literal(declaration(node.body, "policy_version")),
                }
    return dict(sorted(records.items()))


def _platform_file(path: Path, vendor: str, arch: str) -> bool:
    parts = (*path.parts[:-1], path.name.split(".")[0])
    return any(left == vendor and right in {arch, "common"} for left, right in pairwise(parts))


def _target_modules(graph: CodebaseGraph, vendor: str, arch: str) -> list[ModuleInfo]:
    prefix = f"{_TARGET_MODULE}.{vendor}"
    others = ALLOWED_VENDORS.get(vendor, frozenset()) - {arch, "common"}
    return [module for module in graph.modules.values() if matches_module(module.module, prefix)
            and module.module.removeprefix(prefix + ".").partition(".")[0] not in others]


def _symbols(modules: list[ModuleInfo], pattern: str, excluded: tuple[str, ...] = ()) -> list[dict]:
    regex = re.compile(pattern, re.IGNORECASE)
    return [{"path": module.path, "line": item.line, "name": name}
            for module in modules
            for name, item in (
                *((cls.name, cls) for cls in module.classes),
                *((f.name, f) for f in module.functions),
                *((f"{cls.name}.{f.name}", f) for cls in module.classes for f in cls.methods),
            )
            if regex.search(name) and not any(token in name.lower() for token in excluded)]


def _target_assets(graph: CodebaseGraph, root: Path, vendor: str, arch: str) -> dict:
    platform_modules = [module for module in graph.modules.values()
                        if _platform_file(Path(module.path), vendor, arch)]
    codegen = root / SOURCE_DIRECTORY / "compiler/core/codegen"
    ops_dir = root / SOURCE_DIRECTORY / "compiler/ops"
    ftt_arch_vendor = root / FTT_DIRECTORY / "include/ftt/arch" / vendor
    platform_files = [
        path for path in sorted(codegen.rglob("*")) if path.is_file()
        and _platform_file(path.relative_to(codegen), vendor, arch)
    ]
    if ftt_arch_vendor.is_dir():
        platform_files.extend(path for path in sorted(ftt_arch_vendor.iterdir()) if path.is_file())
    if ops_dir.is_dir():
        platform_files.extend(
            path for path in sorted(ops_dir.rglob("*")) if path.is_file()
            and _platform_file(path.relative_to(ops_dir), vendor, arch)
        )
    target_toml = root / SOURCE_DIRECTORY / "compiler/targets" / vendor / f"{arch}.toml"
    op_catalogs = [
        path.relative_to(root).as_posix()
        for path in platform_files
        if path.suffix == ".toml"
    ]
    catalogs = (
        [target_toml.relative_to(root).as_posix(), *op_catalogs]
        if target_toml.is_file()
        else ["src/flagmega/compiler/core/codegen/triton/portable.toml", *op_catalogs]
    )
    return {
        "catalogs": catalogs,
        "microkernels": [
            m.path for m in platform_modules
            if ".families.microkernel." in m.module
            or ".families.platforms." in m.module
            or ".codegen.triton." in m.module
        ],
        "templates": [path.relative_to(root).as_posix() for path in platform_files if path.suffix == ".jinja"],
        "native_assets": [path.relative_to(root).as_posix() for path in platform_files
                          if path.suffix in NATIVE_SUFFIXES],
    }


def query_target(graph: CodebaseGraph, repo_root: Path | str, name: str | None = None) -> dict:
    """Read built-in registration, implementation, hardware TOML, and platform assets for a target."""
    root = Path(repo_root)
    targets = _targets(graph, root)
    if name is None:
        summaries = []
        for entry in targets.values():
            hw = _hardware_profile_for(root, entry["vendor"], entry["arch"])
            summaries.append({
                **entry,
                "hardware_profile": hw["profile"]["path"] if hw is not None else None,
                "schedule_rules_count": len(hw["schedule_rules"]) if hw is not None else 0,
                "fusion_rules_count": len(hw["fusion_rules"]) if hw is not None else 0,
            })
        return {"targets": summaries}
    if name not in targets:
        raise ValueError(f"Unknown target {name!r}; available: {', '.join(targets)}.")
    target = targets[name]
    vendor, arch = target["vendor"], target["arch"]
    modules = _target_modules(graph, vendor, arch)
    other_arches = tuple(sorted(ALLOWED_VENDORS.get(vendor, frozenset()) - {arch, "common"}))
    hal = [m for m in graph.modules.values() if matches_module(m.module, f"flagmega.runtime.hal.{vendor}")]
    arch_terms = "|".join(map(re.escape, (name, name.replace("-", "_"), arch)))
    target_test_prefixes = (
        "src/flagmega/compiler/core/targets/tests/",
        f"src/flagmega/compiler/targets/{vendor}/tests/",
    )
    tests = related_tests(root, re.compile(
        rf"(?<![a-zA-Z0-9])(?:{arch_terms})(?![a-zA-Z0-9])"
        rf"|compiler/core/targets/tests/test_{re.escape(vendor)}_target\.py",
        re.IGNORECASE,
    ))
    tests.sort(key=lambda item: not item["path"].startswith(target_test_prefixes))
    hw = _hardware_profile_for(root, vendor, arch)
    return {
        **target,
        "hardware_profile": hw["profile"] if hw is not None else None,
        "schedule_rules": hw["schedule_rules"] if hw is not None else [],
        "fusion_rules": hw["fusion_rules"] if hw is not None else [],
        "target_modules": [m.path for m in modules],
        "machines": _symbols(modules, r"Machine$", other_arches),
        "capabilities": _symbols(modules, r"Capability$", other_arches),
        "policies": _symbols(modules, r"policy|\.register_", other_arches),
        "target_passes": [m.path for m in modules if ".passes." in m.module and not m.path.endswith("/__init__.py")],
        "device_hal": _symbols(hal, r"DeviceHal$"), **_target_assets(graph, root, vendor, arch),
        "tests": tests,
    }


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _stage_calls(tree: ast.Module, *, registrar: str = "register_stage"):
    for node in tree.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and _call_name(node.value.func) == registrar and node.value.args):
            stage = node.value.args[0]
            if isinstance(stage, ast.Call) and _call_name(stage.func) == "Stage":
                yield stage


def _stage_order(stages: dict[str, dict]) -> list[str]:
    order = {name: i for i, name in enumerate(stages)}
    producers = defaultdict(list)
    for name, stage in stages.items():
        if stage["input_stage"] != stage["output_stage"]:
            producers[stage["output_stage"]].append(name)
    sorter = TopologicalSorter({name: producers[stage["input_stage"]] for name, stage in stages.items()})
    sorter.prepare()
    result = []
    ready = set()
    while sorter.is_active():
        ready.update(sorter.get_ready())
        name = min(ready, key=order.__getitem__)
        ready.remove(name)
        result.append(name)
        sorter.done(name)
    return result


def _executable_nodes(node: ast.AST):
    pending = [node]
    while pending:
        part = pending.pop()
        yield part
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(part.body)
        elif isinstance(part, ast.Lambda):
            pending.append(part.body)
        elif isinstance(part, ast.AnnAssign):
            pending.append(part.target)
            if part.value is not None:
                pending.append(part.value)
        else:
            pending.extend(ast.iter_child_nodes(part))


def _stage_symbols(nodes: list[ast.AST], local_functions: dict[str, ast.AST]) -> tuple[set[str], set[str]]:
    names, hooks = set(), set()
    while nodes:
        for part in _executable_nodes(nodes.pop()):
            if (isinstance(part, ast.Call) and _call_name(part.func) == "apply_target_hook" and len(part.args) > 1
                    and isinstance(hook := literal(part.args[1]), str)):
                hooks.add(hook)
            if not isinstance(part, (ast.Name, ast.Attribute)) or not isinstance(part.ctx, ast.Load):
                continue
            name = _call_name(part)
            if isinstance(part, ast.Attribute) and _call_name(part.value) in {"target", "_target"}:
                hooks.add(name)
            if name not in names and name in local_functions:
                nodes.append(local_functions[name])
            names.add(name)
    return names, hooks


def _definition(reference: str, graph: CodebaseGraph, root: Path, seen: frozenset[str] = frozenset()) -> dict | None:
    module_name, _, symbol = reference.rpartition(".")
    module = graph.modules.get(module_name)
    if module is None or reference in seen:
        return None
    classes = () if module.domain in {"contracts", "ir", "errors"} else module.classes
    for item in (*classes, *module.functions):
        if item.name == symbol:
            return {"name": symbol, "path": module.path, "line": item.line}
    package = module_name if module.path.endswith("/__init__.py") else module_name.rpartition(".")[0]
    binding = module_bindings(read_tree(root, module.path), package).get(symbol)
    return _definition(binding, graph, root, seen | {reference}) if binding else None


def _target_stage_registrations(graph: CodebaseGraph, root: Path) -> dict[str, list[dict]]:
    result = defaultdict(list)
    for module in graph.modules.values():
        if module.domain != "targets" or not any(
            method.name.startswith("register_") for cls in module.classes for method in cls.methods
        ):
            continue
        for registrar in ast.walk(read_tree(root, module.path)):
            if isinstance(registrar, ast.FunctionDef) and registrar.name.startswith("register_"):
                phases = {
                    "register_post_decompose_passes": "rewrite-graph",
                    "register_post_auto_packing_passes": "distribute",
                    "register_fusion_policies": "fuse-regions",
                    "register_schedule_rules": "schedule-kernels",
                }
                stage = phases.get(registrar.name)
                if stage is not None:
                    for name, line in _registered_passes(registrar):
                        result[stage].append({"name": name, "path": module.path, "line": line,
                                              "registrar": registrar.name})
    return result


def _registered_passes(registrar: ast.FunctionDef):
    for node in ast.walk(registrar):
        if isinstance(node, ast.Call) and _call_name(node.func) == "add" and len(node.args) == 2:
            name = literal(node.args[0])
            if isinstance(name, str):
                yield name, node.lineno


def _target_hooks(graph: CodebaseGraph) -> dict[str, list[dict]]:
    hooks = defaultdict(list)
    for module in graph.modules.values():
        if module.domain == "targets":
            for cls in module.classes:
                for method in cls.methods:
                    hooks[method.name].append({"name": f"{cls.name}.{method.name}", "path": module.path,
                                               "line": method.line})
    return hooks


def _stage_records(
    tree: ast.Module, graph: CodebaseGraph, root: Path, path: str, *, registrar: str = "register_stage",
) -> dict[str, dict]:
    bindings = module_bindings(tree, "flagmega")
    local = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    registrations = _target_stage_registrations(graph, root)
    target_hooks = _target_hooks(graph)
    records = {}
    for call in _stage_calls(tree, registrar=registrar):
        name, input_stage, output_stage = map(literal, call.args[:3])
        options = {kw.arg: kw.value for kw in call.keywords}
        transform = call.args[3]
        names, hooks = _stage_symbols([transform], local)
        references = {bindings.get(symbol, f"{_STAGE_MODULE}.{symbol}") for symbol in names}
        if isinstance(transform, ast.Attribute) and isinstance(transform.value, ast.Name):
            module = bindings.get(transform.value.id)
            if module is not None:
                references.add(f"{module}.{transform.attr}")
                hooks.add(transform.attr)
        passes = [entry for ref in sorted(references) if (entry := _definition(ref, graph, root)) is not None]
        passes.extend(entry for hook in sorted(hooks) for entry in target_hooks.get(hook, ()))
        compatible = options.get("compatible_input_stages")
        records[name] = {
            "name": name, "path": path, "line": call.lineno, "input_stage": input_stage, "output_stage": output_stage,
            "output_dialect": literal(options.get("output_dialect")), "selection_point": literal(
                options.get("selection_point"), False),
            "target_extension": literal(options.get("target_extension"), False),
            "compatible_input_stages": (
                sorted(literal(compatible.args[0], ())) if isinstance(compatible, ast.Call) else []
            ),
            "passes": passes, "target_registrations": registrations.get(name, []),
        }
    return records


def query_stage(graph: CodebaseGraph, repo_root: Path | str, name: str | None = None) -> dict:
    """Read macro-stage registrations in pipeline order with source locations."""
    root = Path(repo_root)
    if _STAGE_MODULE not in graph.modules:
        raise ValueError("No stage registry in this checkout.")
    path = graph.modules[_STAGE_MODULE].path
    tree = read_tree(root, path)
    records = _stage_records(tree, graph, root, path)
    extension_records = _stage_records(tree, graph, root, path, registrar="register_target_extension_stage")
    output_dialects = {"imported": "high_level"}
    ordered = []
    for index, key in enumerate(_stage_order(records), 1):
        item = records[key]
        input_dialect = output_dialects.get(item["input_stage"], "high_level")
        output_dialect = item["output_dialect"] or input_dialect
        output_dialects[item["output_stage"]] = output_dialect
        item.update(order=index, input_dialect=input_dialect, output_dialect=output_dialect,
                    aliases=[])
        ordered.append(item)
    extensions = []
    for item in extension_records.values():
        input_dialect = output_dialects.get(item["input_stage"], "high_level")
        output_dialect = item["output_dialect"] or input_dialect
        item.update(order=None, input_dialect=input_dialect, output_dialect=output_dialect, aliases=[])
        extensions.append(item)
    all_records = {**records, **extension_records}
    if name is None:
        return {"stages": ordered, "target_extension_stages": extensions, "aliases": {}}
    if name not in all_records:
        raise ValueError(f"Unknown stage {name!r}; available: {', '.join(all_records)}.")
    return all_records[name]
