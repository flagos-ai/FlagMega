# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bundle imported pure-Python Triton kernel modules into self-contained program sources.

Generated ``program_sources/*.py`` files are loaded by ``flagmega.runtime`` in
environments where ``flagmega.compiler`` is absent or blocked.  Any import of a
pure-Python Triton kernel/config module under ``flagmega.compiler.*`` is
transitively resolved at emit time and embedded as an isolated, digest-keyed,
``linecache``-backed bundle so runtime loading never touches ``flagmega.compiler``.
"""

from __future__ import annotations

import ast
import re
from importlib.resources import files
from pathlib import Path

from flagmega.errors import CodegenError

_BUNDLEABLE_MODULE_RE = re.compile(
    r"^flagmega\.compiler\.(?:"
    r"core\.codegen\.triton\.(?:kernels\._shared|layout)(?:\.|$)"
    r"|ops\.[a-z][a-z0-9_]*\.codegen\.triton\.kernels(?:\.|$)"
    r")"
)

_LOADER_TEMPLATE = '''
import hashlib as _flagmega_hashlib
import linecache as _flagmega_linecache
import types as _flagmega_types

_FLAGMEGA_BUNDLED_MODULES = {}


def _flagmega_load_bundled(name):
    mod = _FLAGMEGA_BUNDLED_MODULES.get(name)
    if mod is not None:
        return mod
    src = _FLAGMEGA_BUNDLED_KERNELS[name]
    digest = _flagmega_hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    filename = f"<flagmega-bundled:{name}:{digest}>"
    _flagmega_linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    mod = _flagmega_types.ModuleType(name)
    mod.__file__ = filename
    mod.__dict__["_flagmega_load_bundled"] = _flagmega_load_bundled
    mod.__dict__["_flagmega_import_bundled"] = _flagmega_import_bundled
    _FLAGMEGA_BUNDLED_MODULES[name] = mod
    try:
        exec(compile(src, filename, "exec"), mod.__dict__)
    except Exception:
        _FLAGMEGA_BUNDLED_MODULES.pop(name, None)
        raise
    return mod


def _flagmega_import_bundled(module_name, attr_name):
    if module_name in _FLAGMEGA_BUNDLED_KERNELS:
        mod = _flagmega_load_bundled(module_name)
        if hasattr(mod, attr_name):
            return getattr(mod, attr_name)
    submod = f"{module_name}.{attr_name}"
    if submod in _FLAGMEGA_BUNDLED_KERNELS:
        return _flagmega_load_bundled(submod)
    return getattr(_flagmega_load_bundled(module_name), attr_name)
'''.lstrip()


def _is_bundleable_module(module_name: str) -> bool:
    return bool(_BUNDLEABLE_MODULE_RE.match(module_name))


def _is_compiler_module(module_name: str) -> bool:
    return module_name == "flagmega.compiler" or module_name.startswith("flagmega.compiler.")


def _resolve_module_file(module_name: str) -> tuple[Path, bool] | None:
    """Return ``(path, is_package)`` for a ``flagmega.*`` module without importing it."""
    parts = module_name.split(".")
    if not parts or parts[0] != "flagmega":
        return None
    base = Path(str(files("flagmega")))
    rel = base.joinpath(*parts[1:])
    py_file = rel.with_suffix(".py")
    if py_file.is_file():
        return py_file, False
    pkg_init = rel / "__init__.py"
    if pkg_init.is_file():
        return pkg_init, True
    return None


def _resolve_relative(current_module: str, is_package: bool, level: int, tail: str | None) -> str:
    pkg_parts = current_module.split(".") if is_package else current_module.split(".")[:-1]
    drop = level - 1
    if drop > len(pkg_parts):
        raise CodegenError(f"Invalid relative import level {level} in {current_module!r}.")
    prefix = pkg_parts[: len(pkg_parts) - drop] if drop else pkg_parts
    return ".".join((*prefix, *(tail.split(".") if tail else ())))


def _statement_line_counts(tree: ast.AST) -> dict[int, int]:
    counts: dict[int, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            lineno = getattr(node, "lineno", None)
            if lineno is not None:
                counts[lineno] = counts.get(lineno, 0) + 1
    return counts


def _require_unshared_lines(stmt_counts: dict[int, int], start_line: int, end_line: int) -> None:
    if any(stmt_counts.get(ln, 0) > 1 for ln in range(start_line, end_line + 1)):
        raise CodegenError(
            f"Semicolon-joined compiler import on line {start_line} is not supported for bundling."
        )


def _rewrite_import_from(
    node: ast.ImportFrom,
    stmt_counts: dict[int, int],
    *,
    current_module: str | None,
    is_package: bool,
) -> tuple[tuple[int, int, str], list[str]] | None:
    if node.level > 0:
        if current_module is None:
            return None
        target_mod = _resolve_relative(current_module, is_package, node.level, node.module)
    else:
        if not node.module:
            return None
        target_mod = node.module
    if not _is_compiler_module(target_mod):
        return None
    if not _is_bundleable_module(target_mod):
        raise CodegenError(
            f"Triton kernel source imports non-bundleable compiler module {target_mod!r}; "
            "runtime loading blocks flagmega.compiler imports."
        )
    start_line = node.lineno
    end_line = node.end_lineno or node.lineno
    _require_unshared_lines(stmt_counts, start_line, end_line)
    indent = " " * node.col_offset
    deps: list[str] = []
    stmts: list[str] = []
    if _resolve_module_file(target_mod) is not None:
        deps.append(target_mod)
    for alias in node.names:
        if alias.name == "*":
            raise CodegenError(f"Wildcard import from {target_mod!r} is not supported in Triton kernels.")
        submod = f"{target_mod}.{alias.name}"
        if _resolve_module_file(submod) is not None:
            deps.append(submod)
        elif _resolve_module_file(target_mod) is None:
            raise CodegenError(f"Cannot resolve Triton kernel module {target_mod!r} for bundling.")
        bind = alias.asname or alias.name
        stmts.append(f"{indent}{bind} = _flagmega_import_bundled({target_mod!r}, {alias.name!r})\n")
    return (start_line - 1, end_line, "".join(stmts)), deps


def _rewrite_import(
    node: ast.Import,
    stmt_counts: dict[int, int],
) -> tuple[tuple[int, int, str], list[str]] | None:
    compiler_aliases = [alias for alias in node.names if _is_compiler_module(alias.name)]
    if not compiler_aliases:
        return None
    if len(compiler_aliases) != len(node.names):
        raise CodegenError("Mixed compiler-kernel and external imports on one line are not supported.")
    start_line = node.lineno
    end_line = node.end_lineno or node.lineno
    _require_unshared_lines(stmt_counts, start_line, end_line)
    indent = " " * node.col_offset
    deps: list[str] = []
    stmts: list[str] = []
    for alias in compiler_aliases:
        if not _is_bundleable_module(alias.name):
            raise CodegenError(
                f"Triton kernel source imports non-bundleable compiler module {alias.name!r}; "
                "runtime loading blocks flagmega.compiler imports."
            )
        if not alias.asname:
            raise CodegenError(
                f"Bare `import {alias.name}` without `as` alias is not supported in Triton kernel bundles; "
                "use `from ... import ...` or `import ... as <alias>`."
            )
        deps.append(alias.name)
        stmts.append(f"{indent}{alias.asname} = _flagmega_load_bundled({alias.name!r})\n")
    return (start_line - 1, end_line, "".join(stmts)), deps


def _rewrite_source_imports(
    source: str,
    *,
    current_module: str | None = None,
    is_package: bool = False,
) -> tuple[str, list[str]]:
    """Rewrite all compiler-kernel imports in ``source`` and reject non-bundleable compiler imports."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    stmt_counts = _statement_line_counts(tree)
    replacements: list[tuple[int, int, str]] = []
    deps: list[str] = []

    for node in ast.walk(tree):
        rewritten = None
        if isinstance(node, ast.ImportFrom):
            rewritten = _rewrite_import_from(
                node, stmt_counts, current_module=current_module, is_package=is_package,
            )
        elif isinstance(node, ast.Import):
            rewritten = _rewrite_import(node, stmt_counts)
        if rewritten is not None:
            rep, node_deps = rewritten
            replacements.append(rep)
            deps.extend(node_deps)

    if not replacements:
        return source, deps

    replacements.sort(key=lambda item: item[0], reverse=True)
    for start, end, replacement in replacements:
        lines[start:end] = [replacement]
    return "".join(lines), deps


def _collect_bundled_modules(roots: list[str]) -> dict[str, str]:
    collected: dict[str, str] = {}
    visiting: set[str] = set()

    def visit(module_name: str) -> None:
        if module_name in collected or module_name in visiting:
            return
        resolved = _resolve_module_file(module_name)
        if resolved is None:
            raise CodegenError(f"Cannot resolve Triton kernel module {module_name!r} for bundling.")
        path, is_pkg = resolved
        visiting.add(module_name)
        raw = path.read_text(encoding="utf-8")
        rewritten, deps = _rewrite_source_imports(raw, current_module=module_name, is_package=is_pkg)
        for dep in deps:
            visit(dep)
        visiting.remove(module_name)
        collected[module_name] = rewritten

    for root in roots:
        visit(root)
    return collected


def bundle_triton_kernel_imports(source: str) -> str:
    """Embed transitively imported ``flagmega.compiler.*`` Triton kernel modules into ``source``."""
    if "flagmega.compiler" not in source:
        return source
    rewritten, roots = _rewrite_source_imports(source)
    if not roots:
        return source
    bundled = _collect_bundled_modules(roots)
    entries = ",\n".join(f"    {name!r}: {code!r}" for name, code in bundled.items())
    preamble = f"_FLAGMEGA_BUNDLED_KERNELS = {{\n{entries},\n}}\n{_LOADER_TEMPLATE}\n"
    tree = ast.parse(rewritten)
    insert_line = 0
    for node in tree.body:
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        is_docstring = (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        if is_future or is_docstring:
            insert_line = node.end_lineno or node.lineno
        else:
            break
    if insert_line == 0:
        return preamble + rewritten
    lines = rewritten.splitlines(keepends=True)
    lines.insert(insert_line, "\n" + preamble)
    return "".join(lines)


__all__ = ["bundle_triton_kernel_imports"]
