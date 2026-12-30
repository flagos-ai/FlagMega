# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check module hygiene: shadowing, import hooks, template imports, and catalog layout."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from flagmega.compiler.core.codegen.categories import KERNEL_FAMILY_CATEGORIES, OP_CATEGORY_SET
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding, PythonSource, imports
from flagmega.lint.core.vocab import ALLOWED_VENDORS

MODULE_HYGIENE = "arch/module-hygiene"
_FACADE_LIMITS = {
    "ir/functional.py": 200,
    "compiler/core/rewrite/pattern_match/functional.py": 200,
    "compiler/core/passes/tir/bufferize/planner.py": 300,
    "compiler/core/passes/functions/propagate_distributed_boundary_layout.py": 150,
    "compiler/core/codegen/triton/programs/pipeline_source.py": 150,
}
_MAX_MODULE_LINES = 2500
_CALLABLE_EXPORTS = {
    "flagmega.ir.fusion",
    "flagmega.ir.types.data_type",
}
_TEMPLATE_IMPORT = re.compile(
    r"^[ \t]*((?:from[ \t]+[\w.]+[ \t]+import|import)[ \t]+(?:\([^)]*\)|(?:\\\n|[^\n;#])+))",
    re.MULTILINE,
)
_JINJA_TAG = re.compile(r"(?P<expression>\{\{.*?\}\})|\{%.*?%\}|\{#.*?#\}", re.DOTALL)
_META_PATH_MUTATORS = frozenset({
    "append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort",
    "__delitem__", "__iadd__", "__imul__", "__setitem__",
})

_TRITON = "compiler/core/codegen/triton"
_TRITON_FILES = {
    "__init__.py", "backend.py", "cost_hooks.py", "cost_model.py", "implementation.py",
    "lowering.py", "module.py.jinja", "portable.toml", "program_emitter.py", "programs.py.jinja",
    "registry.py", "renderer.py", "scheduler.py", "selection.py", "synthesizer.py", "templates.py",
    "tir_package.py",
}
_TRITON_PACKAGES = {
    "descriptors", "entrypoints", "families", "formats",
    "kernels", "layout", "programs", "traits",
}
_TRITON_CORE_FAMILY_FILES = {"__init__.py", "legacy_cost_estimates.py", "legacy_workload.py"}
_TRITON_CORE_FAMILY_DIRS = {"bindings", "microkernel", "platforms", "selection", "templates"}
_RENDERERS = "flagmega.compiler.core.codegen.triton.families.bindings"
_LEVELS = {
    category: level
    for level, categories in enumerate((
        ("common",),
        ("distributed",),
        ("tensor", "elementwise"),
        ("norm",),
        ("matmul", "conv", "attention", "recurrent", "moe", "residual", "embedding", "sampling"),
    ))
    for category in categories
}
_CATEGORY_ROOTS = {
    f"{_TRITON}/families/bindings": {"__init__.py", "common.py"},
    f"{_TRITON}/families/selection": {
        "__init__.py", "core.py", "dispatch.py", "fixed_tensor_tiles.py", "loader.py", "workspaces.py",
    },
    f"{_TRITON}/families/microkernel": {"__init__.py", "core.py", "materialization.py", "selection.py"},
    "ir/ops/nn": {"__init__.py"},
}
_OLD_ROOTS = (
    f"{_TRITON}/abi", f"{_TRITON}/candidates", f"{_TRITON}/catalogs",
    f"{_TRITON}/microkernels", f"{_TRITON}/renderers",
    "compiler/core/codegen/cpp/kernels", "ir/ops/ftt", "compiler/rules/ftt", "compiler/targets/nvidia/ops",
)


def _package_bindings(source: PythonSource) -> Iterator[tuple[int, str, str | None]]:
    pending = list(source.tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.lineno, node.name, None
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                yield node.lineno, bound, alias.name if alias.asname else bound
        elif isinstance(node, ast.ImportFrom):
            edges = imports(node, source.module)
            for alias, edge in zip(node.names, edges, strict=True):
                yield node.lineno, alias.asname or alias.name, edge.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                        yield node.lineno, name.id, None
        else:
            pending.extend(child for child in ast.iter_child_nodes(node)
                           if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)))


def _check_shadows(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    children: dict[str, set[str]] = defaultdict(set)
    for module in sources:
        parent, _, name = module.rpartition(".")
        children[parent].add(name)
    for source in sources.values():
        if not source.is_package or source.module not in children:
            continue
        for line, name, origin in _package_bindings(source):
            child = f"{source.module}.{name}"
            if name in children[source.module] and child not in _CALLABLE_EXPORTS and origin != child:
                yield source.finding(MODULE_HYGIENE, line, f"Package binding shadows submodule {child}")


def _check_meta_path(source: PythonSource) -> Iterator[Finding]:
    nodes = tuple(ast.walk(source.tree))
    sys_names = {"sys"}
    path_names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            sys_names.update(alias.asname or alias.name for alias in node.names if alias.name == "sys")
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            path_names.update(alias.asname or alias.name for alias in node.names if alias.name == "meta_path")

    def sys_module(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id in sys_names

    def meta_path(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute) and node.attr == "meta_path" and sys_module(node.value)
            or isinstance(node, ast.Name) and node.id in path_names
        )

    for node in nodes:
        if _mutates_meta_path(node, sys_module, meta_path):
            yield source.finding(MODULE_HYGIENE, node.lineno, "Do not mutate sys.meta_path")


def _mutates_meta_path(node: ast.AST, sys_module, meta_path) -> bool:
    if isinstance(node, ast.Attribute) and meta_path(node):
        return isinstance(node.ctx, (ast.Store, ast.Del))
    if isinstance(node, ast.Subscript) and meta_path(node.value):
        return isinstance(node.ctx, (ast.Store, ast.Del))
    if isinstance(node, ast.AugAssign) and meta_path(node.target):
        return True
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute):
        return node.func.attr in _META_PATH_MUTATORS and meta_path(node.func.value)
    return (
        isinstance(node.func, ast.Name) and node.func.id in {"setattr", "delattr"}
        and len(node.args) >= 2 and sys_module(node.args[0])
        and isinstance(node.args[1], ast.Constant) and node.args[1].value == "meta_path"
    )


def _check_template_imports(path: Path, source_root: Path, modules: set[str]) -> Iterator[Finding]:
    relative = path.relative_to(source_root)
    package = ".".join(("flagmega", *relative.parts[:-1]))
    template = path.read_text(encoding="utf-8")
    if "flagmega." not in template and "from ." not in template:
        return
    text = _JINJA_TAG.sub(
        lambda match: ("_template_expression" if match["expression"] else "") + "\n" * match[0].count("\n"),
        template,
    )
    for match in _TEMPLATE_IMPORT.finditer(text):
        fragment = match[1].strip()
        if "flagmega" not in fragment and not fragment.startswith("from ."):
            continue
        line_offset = text.count("\n", 0, match.start())
        try:
            edges = tuple(imports(ast.parse(fragment), package))
        except (ImportError, SyntaxError) as error:
            yield Finding(MODULE_HYGIENE, (SOURCE_DIRECTORY / relative).as_posix(), line_offset + 1, str(error))
            continue
        for edge in edges:
            target = edge.parent or edge.name
            if target.startswith("flagmega.") and target not in modules and "_template_expression" not in target:
                yield Finding(
                    MODULE_HYGIENE, (SOURCE_DIRECTORY / relative).as_posix(), line_offset + edge.line,
                    f"Template imports an unknown module {target}",
                )


def _layout_finding(root: Path, path: Path, message: str) -> Finding:
    return Finding(MODULE_HYGIENE, (SOURCE_DIRECTORY / path.relative_to(root)).as_posix(), 1, message)


def _live_dirs(path: Path) -> set[Path]:
    if not path.is_dir():
        return set()
    return {item for item in path.iterdir() if item.is_dir() and any(
        file.is_file() and file.suffix not in {".pyc", ".pyo"} for file in item.rglob("*")
    )}


def _catalog_layout(root: Path) -> Iterator[Finding]:
    for name, allowed in _CATEGORY_ROOTS.items():
        base = root / name
        allowed_dirs = OP_CATEGORY_SET | {"platforms"} if name.startswith(f"{_TRITON}/") else OP_CATEGORY_SET
        for directory in sorted(_live_dirs(base)):
            if directory.name not in allowed_dirs:
                yield _layout_finding(root, directory, "Expected an operator category directory")
        for path in sorted(base.glob("*.py")):
            if path.name not in allowed:
                yield _layout_finding(root, path, "Place operator modules under their category")
    for name in _OLD_ROOTS:
        for path in sorted((root / name).rglob("*")):
            if path.is_file() and path.suffix not in {".pyc", ".pyo"}:
                yield _layout_finding(root, path, "Obsolete operator directory")
    base = root / _TRITON
    for directory in sorted(_live_dirs(base)):
        if directory.name not in _TRITON_PACKAGES | {"tests"}:
            yield _layout_finding(root, directory, "Unexpected Triton package directory")
    if base.is_dir():
        for file in sorted(base.iterdir()):
            if file.is_file() and file.name not in _TRITON_FILES:
                yield _layout_finding(root, file, "Put new Triton implementation modules in a backend package")


def _core_codegen_layout(root: Path) -> Iterator[Finding]:
    """Ensure core codegen stays free of per-op templates and per-op family modules."""
    for core_dir in (
        f"{_TRITON}/kernels",
        "compiler/core/codegen/cpp/templates/kernels",
        "compiler/core/codegen/cpp/templates/shared",
    ):
        base = root / core_dir
        if not base.is_dir():
            continue
        for file in sorted(base.iterdir()):
            if file.is_file() and file.name != "__init__.py":
                yield _layout_finding(
                    root, file, "Place operator kernel templates under compiler/ops/<category>/codegen/",
                )
        for directory in sorted(_live_dirs(base)):
            if directory.name != "_shared":
                yield _layout_finding(
                    root, directory,
                    "Operator kernel templates belong under compiler/ops/<category>/codegen/",
                )
    families_root = root / f"{_TRITON}/families"
    if not families_root.is_dir():
        return
    for file in sorted(families_root.glob("*.py")):
        if file.name not in _TRITON_CORE_FAMILY_FILES:
            yield _layout_finding(
                root, file,
                "Operator Triton selection modules belong under compiler/ops/<category>/codegen/triton/",
            )
    for directory in sorted(_live_dirs(families_root)):
        if directory.name not in _TRITON_CORE_FAMILY_DIRS:
            yield _layout_finding(
                root, directory,
                "Operator Triton packages belong under compiler/ops/<category>/codegen/triton/",
            )


def _target_toml_layout(root: Path) -> Iterator[Finding]:
    """Ensure bundled vendor target TOMLs hold hardware profiles, not per-op implementations or schedule rules."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    targets_root = root / "compiler/targets"
    if not targets_root.is_dir():
        return
    for vendor_dir in sorted(targets_root.iterdir()):
        if not vendor_dir.is_dir() or vendor_dir.name not in ALLOWED_VENDORS:
            continue
        for toml_path in sorted(vendor_dir.glob("*.toml")):
            try:
                doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            op_impls = [e for e in doc.get("implementations", ()) if e.get("family") != "buffer_plan"]
            if op_impls:
                yield _layout_finding(
                    root, toml_path,
                    "Place operator [[implementations]] under compiler/ops/<category>/codegen/platforms/",
                )
            if doc.get("schedule_rules"):
                yield _layout_finding(
                    root, toml_path,
                    "Place operator [[schedule_rules]] under compiler/ops/<category>/codegen/platforms/",
                )
            if doc.get("fusion_rules"):
                yield _layout_finding(
                    root, toml_path,
                    "Place operator [[fusion_rules]] under compiler/ops/fused/codegen/platforms/",
                )


def _kernel_layout(root: Path) -> Iterator[Finding]:
    from flagmega.compiler.core.codegen.triton.programs import call_render_registry as _  # noqa: F401

    yield from _core_codegen_layout(root)
    yield from _target_toml_layout(root)
    ops_root = root / "compiler/ops"
    if not ops_root.is_dir():
        return
    for category_dir in sorted(_live_dirs(ops_root)):
        category = category_dir.name
        if category not in OP_CATEGORY_SET:
            continue
        for tpl_root in (
            category_dir / "codegen/triton/templates",
            category_dir / "codegen/cpp/templates/kernels",
        ):
            if not tpl_root.is_dir():
                continue
            for file in sorted(tpl_root.iterdir()):
                if file.is_file() and file.name != "__init__.py":
                    yield _layout_finding(root, file, "Place kernel templates under their family")
            for family in sorted(_live_dirs(tpl_root)):
                if family.name == "_synthesized":
                    continue
                if KERNEL_FAMILY_CATEGORIES.declared_category(family.name) != category:
                    yield _layout_finding(
                        root, family, f"Kernel family {family.name!r} is outside its registered category",
                    )


def _renderer_edges(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    renderers = {name: source for name, source in sources.items()
                 if name == _RENDERERS or name.startswith(_RENDERERS + ".")}
    modules = set(sources)
    graph: TopologicalSorter[str] = TopologicalSorter()
    for name, source in renderers.items():
        caller = name.removeprefix(_RENDERERS + ".").split(".")[0]
        for edge in source.imports:
            target = edge.resolve(modules)
            if target == "flagmega.compiler.core.codegen.triton.kernel_call_renderers":
                yield source.finding(MODULE_HYGIENE, edge.line, "Renderer must not depend on its facade")
            if not target.startswith(_RENDERERS + "."):
                continue
            callee = target.removeprefix(_RENDERERS + ".").split(".")[0]
            if name == _RENDERERS or not (
                caller == callee != "common" or _LEVELS.get(callee, 99) < _LEVELS.get(caller, -1)
            ):
                yield source.finding(
                    MODULE_HYGIENE, edge.line, f"Renderer category edge {caller} -> {callee} is forbidden",
                )
            if target not in renderers:
                yield source.finding(MODULE_HYGIENE, edge.line, f"Renderer dependency {target} does not exist")
            graph.add(name, target)
    try:
        graph.prepare()
    except CycleError as error:
        cycle = error.args[1]
        yield renderers[cycle[0]].finding(MODULE_HYGIENE, 1, "Renderer import cycle: " + " -> ".join(cycle))


def _check_operator_layout(sources: Mapping[str, PythonSource], source_root: Path) -> Iterator[Finding]:
    yield from _catalog_layout(source_root)
    yield from _kernel_layout(source_root)
    yield from _renderer_edges(sources)
    for source in sources.values():
        if source.path.as_posix().startswith(f"{_TRITON}/catalogs/") and len(source.text.splitlines()) >= 400:
            yield source.finding(MODULE_HYGIENE, 400, "Catalog modules must have fewer than 400 lines")


def check_hygiene(
    sources: Mapping[str, PythonSource], source_root: Path, changed: set[Path],
) -> Iterator[Finding]:
    modules = set(sources)
    yield from _check_shadows(sources)
    retired = source_root / "_module_relocations.py"
    if retired.exists():
        path = SOURCE_DIRECTORY / retired.relative_to(source_root)
        yield Finding(MODULE_HYGIENE, path.as_posix(), 1, "Module relocation hooks are forbidden")
    for source in sources.values():
        yield from _check_meta_path(source)
        cap = _FACADE_LIMITS.get(source.path.as_posix())
        if cap is None and SOURCE_DIRECTORY / source.path in changed:
            cap = _MAX_MODULE_LINES
        if cap is not None and (count := len(source.text.splitlines())) > cap:
            yield source.finding(MODULE_HYGIENE, cap + 1, f"Module has {count} lines and its limit is {cap}")
    for path in sorted(source_root.rglob("*.jinja")):
        yield from _check_template_imports(path, source_root, modules)
    yield from _check_operator_layout(sources, source_root)


def run_module_hygiene(ctx: LintContext) -> Iterator[Finding]:
    yield from check_hygiene(ctx.sources, ctx.source_root, ctx.changed)


__all__ = ["MODULE_HYGIENE", "check_hygiene", "run_module_hygiene"]
