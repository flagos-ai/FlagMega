# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plugin, runtime, memory-driver, and FTT ISA-boundary isolation rules."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator, Mapping
from fnmatch import fnmatchcase
from pathlib import Path

from flagmega.lint.core.ast_utils import FUNCTION_NODES, environment_mutations, name_of
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import FTT_DIRECTORY, SOURCE_DIRECTORY, Finding, PythonSource
from flagmega.lint.core.vocab import FTT_ARCH, matches_module
from flagmega.lint.rules.arch.layers import classify_module

PLUGIN_ISOLATION = "arch/plugin-isolation"
RUNTIME_ISOLATION = "arch/runtime-isolation"
NO_DIRECT_DRIVER_IN_MEMORY = "arch/no-direct-driver-in-memory"
FTT_BOUNDARY = "arch/ftt-arch-boundary"

_OTHER_HAL = re.compile(r"(?<![a-z0-9])(?:ascend|amd|gfx[0-9]*)(?![a-z0-9])", re.I)
_FORBIDDEN_MEMORY_DRIVER_LIBS = (
    "libcuda", "libcudart", "libamdhip", "libascendcl", "libc.so",
)
_FTT_HEADERS = (
    "arch_types.h", "primitive_ops*.h", "vector_ops.h", "vector.h", "ukernels*.h",
    "quant_codec*.h", "memory.h", "runtime.h", "distributed.h", "host_api.h",
)


def _declares_member(node: ast.stmt, name: str) -> bool:
    if isinstance(node, FUNCTION_NODES):
        return node.name == name
    if isinstance(node, ast.AnnAssign):
        return name_of(node.target) == name
    return isinstance(node, ast.Assign) and any(name_of(target) == name for target in node.targets)


def _legacy_target_call(module: str, node: ast.Call) -> bool:
    if isinstance(node.func, ast.Attribute) and node.func.attr == "for_module":
        return True
    return module in {"flagmega.compiler", "flagmega.compiler.core.driver"} and (
        name_of(node.func) in {"copy", "deepcopy"}
        and any(
            name_of(value) == "get_target" or isinstance(value, ast.Call) and name_of(value.func) == "get_target"
            for value in (*node.args, *(kw.value for kw in node.keywords))
        )
    )


def check_plugins(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    for source in sources.values():
        if source.path.parts[:2] == ("compiler", "core") and len(source.path.parts) > 2:
            parts = source.path.parts[2:]
        elif source.path.parts[:1] == ("compiler",) and len(source.path.parts) > 1:
            parts = source.path.parts[1:]
        else:
            parts = source.path.parts
        root = parts[0]
        for edge in source.imports:
            target = edge.name
            forbidden = (
                root == "codegen" and len(parts) > 1 and parts[1] not in {"triton", "cpp"}
                and any(matches_module(target, prefix)
                        for prefix in ("flagmega.compiler.core.codegen.triton", "flagmega.compiler.core.codegen.cpp"))
                or root == "targets" and matches_module(target, "flagmega.compiler.core.codegen")
                or root == "codegen" and matches_module(target, "flagmega.compiler.targets")
                or root == "artifacts" and any(matches_module(target, prefix) for prefix in (
                    "flagmega.compiler.core.codegen.triton",
                    "flagmega.compiler.core.codegen.cpp",
                    "flagmega.compiler.core.importer",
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


_VENDOR_OWNED_RUNTIME_PREFIXES = (
    ("runtime", "hal"),
    ("runtime", "backends", "triton", "kernels"),
    ("runtime", "backends", "cpp", "platforms"),
)


def _platform_dispatcher_exports(source: PythonSource | None) -> set[str]:
    if source is None:
        return set()
    for node in source.tree.body:
        if (isinstance(node, ast.Assign)
                and any(name_of(target) == "__all__" for target in node.targets)
                and isinstance(node.value, (ast.List, ast.Tuple, ast.Set))):
            return {
                item.value for item in node.value.elts
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            }
    return set()


def _foreign_vendor_platform(path: Path, target: str) -> str | None:
    package = "flagmega.abi.platforms"
    if not target.startswith(package + "."):
        return None
    vendor = target[len(package) + 1:].split(".", 1)[0]
    if not vendor:
        return None
    owner = next((
        path.parts[len(prefix)]
        for prefix in _VENDOR_OWNED_RUNTIME_PREFIXES
        if path.parts[:len(prefix)] == prefix and len(path.parts) > len(prefix)
    ), None)
    return None if owner == vendor else vendor


def check_runtime(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    modules = set(sources)
    platform_exports = _platform_dispatcher_exports(sources.get("flagmega.abi.platforms"))
    for source in sources.values():
        if source.path.parts[0] != "runtime":
            continue
        reported: set[tuple[int, str]] = set()
        for edge in source.imports:
            target = edge.resolve(modules)
            if (target == "flagmega.abi.platforms" and edge.parent == target
                    and "flagmega.abi.platforms" in sources):
                imported_name = edge.name.removeprefix(target + ".")
                if imported_name != "*" and imported_name not in platform_exports:
                    target = edge.name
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
                reported.add((edge.line, edge.name))
            elif vendor := _foreign_vendor_platform(source.path, target):
                yield source.finding(
                    RUNTIME_ISOLATION, edge.line,
                    f"Runtime imports another vendor's ABI platform package {target} ({vendor})",
                )
                reported.add((edge.line, edge.name))
        yield from _runtime_structure(source, reported)


def _runtime_structure(source: PythonSource, reported: set[tuple[int, str]] | None = None) -> Iterator[Finding]:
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
            if (reported is None or (edge.line, edge.name) not in reported) and _OTHER_HAL.search(edge.name):
                yield source.finding(RUNTIME_ISOLATION, edge.line, f"Non-NVIDIA import in NVIDIA HAL: {edge.name}")
        for node in ast.walk(source.tree):
            value = node.value if isinstance(node, ast.Constant) else name_of(node)
            if isinstance(value, str) and _OTHER_HAL.search(value):
                yield source.finding(RUNTIME_ISOLATION, node.lineno, f"Non-NVIDIA logic in NVIDIA HAL: {value!r}")
    if source.path == Path("runtime/core/loader.py"):
        for line in environment_mutations(source.tree):
            yield source.finding(RUNTIME_ISOLATION, line, "The loader must leave process environment to the HAL")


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


_FTT_KERNELS = Path("include/ftt/kernels")
_RETIRED_RVV_DUPLICATES = frozenset({
    Path("include/ftt/arch/canaan/primitive_ops.h"),
    Path("include/ftt/arch/canaan/primitive_ops_math.h"),
    Path("include/ftt/arch/canaan/primitive_ops_rvv.h"),
    Path("include/ftt/arch/spacemit/ukernels_rvv.h"),
    Path("include/ftt/arch/spacemit/ukernels_rvv_recurrent.h"),
})
_RISCV64_ARCH = Path("include/ftt/arch/riscv64")
_RISCV64_VENDOR_TOKENS = re.compile(r"(?<![a-z0-9])(?:canaan|k230|spacemit|spacemit_k3|k3)(?![a-z0-9])", re.I)
_CPP_COMMENT_OR_LITERAL_RE = re.compile(
    r'(R"([^\s()\\]{0,16})\(.*?\)\2"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*.*?\*/',
    re.S,
)
_SHARED_RISCV64_OP_SUFFIXES = frozenset({".h", ".hpp", ".cpp", ".inc", ".jinja"})


def _strip_cpp_comments(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return match.group(1)
        newlines = match.group(0).count("\n")
        return (" " + "\n" * newlines) if newlines else " "

    return _CPP_COMMENT_OR_LITERAL_RE.sub(_replace, text)


def _is_shared_riscv64_op_file(path: Path) -> bool:
    if path.suffix not in _SHARED_RISCV64_OP_SUFFIXES:
        return False
    parts = path.parts
    if len(parts) < 6 or parts[:2] != ("compiler", "ops"):
        return False
    return any(parts[idx] == "platforms" and parts[idx + 1] == "riscv64" for idx in range(len(parts) - 2))


def _scan_riscv64_vendor_tokens(full: Path, display_path: str, label: str) -> Iterator[Finding]:
    if not full.is_file():
        return
    stripped = _strip_cpp_comments(full.read_text(encoding="utf-8", errors="ignore"))
    for lineno, line in enumerate(stripped.splitlines(), 1):
        match = _RISCV64_VENDOR_TOKENS.search(line)
        if match:
            yield Finding(
                FTT_BOUNDARY,
                display_path,
                lineno,
                f"{label} must not reference vendor token {match.group(0)!r}",
            )


def check_ftt_boundary(
    paths: Iterable[Path],
    *,
    root: Path | None = None,
    source_paths: Iterable[Path] = (),
) -> Iterator[Finding]:
    for path in paths:
        if path in _RETIRED_RVV_DUPLICATES:
            yield Finding(
                FTT_BOUNDARY,
                (FTT_DIRECTORY / path).as_posix(),
                1,
                "Retired duplicate RVV header; share ISA primitives under include/ftt/arch/riscv64/ instead",
            )
            continue
        if path.is_relative_to(_FTT_KERNELS) and path.suffix in {".h", ".hpp"}:
            yield Finding(
                FTT_BOUNDARY,
                (FTT_DIRECTORY / path).as_posix(),
                1,
                "Op kernels belong under compiler/ops/<domain>/codegen/cpp/include/, not src/ftt/include/ftt/kernels/",
            )
        elif (path.is_relative_to(FTT_ARCH) and len(path.parts) > len(FTT_ARCH.parts) + 1
                and not any(fnmatchcase(path.name, pattern) for pattern in _FTT_HEADERS)):
            yield Finding(FTT_BOUNDARY, (FTT_DIRECTORY / path).as_posix(), 1, "Expected an ISA-binding header")
        elif root is not None and path.is_relative_to(_RISCV64_ARCH) and path.suffix in {".h", ".hpp"}:
            yield from _scan_riscv64_vendor_tokens(
                root / FTT_DIRECTORY / path,
                (FTT_DIRECTORY / path).as_posix(),
                "Shared riscv64 ISA header",
            )
    if root is not None:
        for source_path in source_paths:
            if _is_shared_riscv64_op_file(source_path):
                yield from _scan_riscv64_vendor_tokens(
                    root / SOURCE_DIRECTORY / source_path,
                    (SOURCE_DIRECTORY / source_path).as_posix(),
                    "Shared riscv64 operator file",
                )


def run_plugin_isolation(ctx: LintContext) -> Iterator[Finding]:
    yield from check_plugins(ctx.sources)


def run_runtime_isolation(ctx: LintContext) -> Iterator[Finding]:
    yield from check_runtime(ctx.sources)


def run_no_direct_driver_in_memory(ctx: LintContext) -> Iterator[Finding]:
    yield from check_no_direct_driver_in_memory(ctx.sources.values())


def run_ftt_boundary(ctx: LintContext) -> Iterator[Finding]:
    yield from check_ftt_boundary(ctx.ftt_paths, root=ctx.repo_root, source_paths=ctx.paths)


__all__ = [
    "FTT_BOUNDARY",
    "NO_DIRECT_DRIVER_IN_MEMORY",
    "PLUGIN_ISOLATION",
    "RUNTIME_ISOLATION",
    "check_ftt_boundary",
    "check_no_direct_driver_in_memory",
    "check_plugins",
    "check_runtime",
    "run_ftt_boundary",
    "run_no_direct_driver_in_memory",
    "run_plugin_isolation",
    "run_runtime_isolation",
]
