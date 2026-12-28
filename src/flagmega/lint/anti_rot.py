# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep compute, backend sources, and fusion at their owning boundaries."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
from fnmatch import fnmatchcase
from pathlib import Path

from flagmega.lint.architecture import name_of
from flagmega.lint.layers import matches_module
from flagmega.lint.safety import _aliases, _member
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, line_count

RUNTIME_KERNELS = "arch/no-runtime-kernels"
CROSS_BACKEND = "arch/no-cross-backend-templates"
MODEL_MAGIC = "arch/no-hardcoded-model-magic"
OPAQUE_ARTIFACTS = "arch/no-opaque-adapters-or-run-artifacts"
POST_CODEGEN_FUSION = "arch/no-post-codegen-fusion"
NO_TIR_FUSION = "arch/no-tir-fusion"
FTT_BOUNDARY = "arch/ftt-arch-boundary"
FTT_ARCH = Path("codegen/cpp/ftt/include/ftt/arch")

_NATIVE_COMPUTE = (".c", ".cu", ".hip")
_TRITON_FOREIGN = (".cu", ".cu.jinja", ".hip", ".hip.jinja", ".cpp", ".cpp.jinja", ".h", ".hpp")
_FTT_HEADERS = (
    "arch_types.h", "primitive_ops*.h", "vector_ops.h", "vector.h", "ukernels*.h",
    "quant_codec*.h", "memory.h", "runtime.h", "distributed.h", "host_api.h",
)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_RUNTIME_NATIVE = (Path("runtime/hal/hexagon/common"), Path("runtime/native"))
_RUN_STEM = re.compile(r"^_?r\d{2,}_|_r\d{3}_")
_ADAPTER_STEM = re.compile(r"^[a-z]+\d{2,}$")
_VARIANT_STEM = re.compile(r"_t\d+$|_v[2-9]$")
_LAYER_TABLE = re.compile(r"^_(?:(?:[A-Z0-9]+_)*WEIGHTS_BASE|(?:[A-Z0-9]+_)*LAYERS)$")
_FUSION_PASS = re.compile(r"^_?apply_(?:\w+_)?fusions?$")
_SYMBOL_MATCH = {
    "compile", "search", "match", "fullmatch", "find", "rfind", "findall", "finditer",
    "startswith", "endswith", "split", "rsplit", "partition", "rpartition", "replace", "sub", "subn",
}
_LIST_MUTATION = {"append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort"}


def _adapter_directory(part: str) -> bool:
    return part.endswith("_adapters")


def _runtime_path(path: Path, source_root: Path) -> str | None:
    if path.parts[0] != "runtime" or any(path.is_relative_to(directory) for directory in _RUNTIME_NATIVE):
        return None
    if (path.name.endswith(_NATIVE_COMPUTE)
            and (not path.is_relative_to("runtime/hal") or line_count(source_root / path) > 200)):
        return "Native compute source belongs in a codegen backend"
    if (path.name != "__init__.py" and path.name.endswith((".py", ".jinja"))
            and any(part == "kernels" or _adapter_directory(part) for part in path.parts[1:-1])):
        return "Runtime kernel and compute adapter implementations belong in a codegen backend"
    return None


def _kernel_decorators(source: PythonSource) -> Iterator[Finding]:
    if (source.path.parts[0] != "runtime" or any(source.path.is_relative_to(path) for path in _RUNTIME_NATIVE)
            or "@" not in source.text):
        return
    triton, jit = _aliases(source.tree, "triton", {"jit"})
    language, _ = _aliases(source.tree, "triton.language", set())
    language.add("tl")
    for node in ast.walk(source.tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == "triton":
            language.update(alias.asname or alias.name for alias in node.names if alias.name == "language")
    for node in ast.walk(source.tree):
        if not isinstance(node, _FUNCTIONS):
            continue
        for decorator in node.decorator_list:
            expr = decorator.func if isinstance(decorator, ast.Call) else decorator
            is_jit = _member(expr, triton, jit) == "jit"
            is_language = isinstance(expr, ast.Attribute) and (
                isinstance(expr.value, ast.Name) and expr.value.id in language
                or isinstance(expr.value, ast.Attribute)
                and isinstance(expr.value.value, ast.Name)
                and expr.value.value.id in triton and expr.value.attr == "language"
            )
            if is_jit or is_language:
                yield source.finding(RUNTIME_KERNELS, decorator.lineno, "Triton kernel definition in runtime")


def check_runtime_kernels(
    source_root: Path, paths: Iterable[Path], sources: Iterable[PythonSource],
) -> Iterator[Finding]:
    for path in paths:
        if message := _runtime_path(path, source_root):
            yield Finding(RUNTIME_KERNELS, (SOURCE_DIRECTORY / path).as_posix(), 1, message)
    for source in sources:
        yield from _kernel_decorators(source)


def check_cross_backend(paths: Iterable[Path], sources: Iterable[PythonSource]) -> Iterator[Finding]:
    for path in paths:
        backend = path.parts[:2]
        if (backend == ("codegen", "triton") and path.name.endswith(_TRITON_FOREIGN)
                or backend == ("codegen", "cpp") and path.name.endswith(".py.jinja")):
            yield Finding(CROSS_BACKEND, (SOURCE_DIRECTORY / path).as_posix(), 1, "Source belongs to another backend")
    for source in sources:
        if source.path.parts[:2] == ("codegen", "cpp"):
            for edge in source.imports:
                if matches_module(edge.name, "triton"):
                    yield source.finding(CROSS_BACKEND, edge.line, f"C++ codegen imports {edge.name}")


def _module_statements(tree: ast.Module) -> Iterator[ast.stmt]:
    pending = list(reversed(tree.body))
    while pending:
        statement = pending.pop()
        yield statement
        if isinstance(statement, (*_FUNCTIONS, ast.ClassDef)):
            continue
        children = ast.iter_child_nodes(statement)
        pending.extend(reversed([
            child for node in children
            for child in (tuple(node.body) if isinstance(node, (ast.ExceptHandler, ast.match_case)) else (node,))
            if isinstance(child, ast.stmt)
        ]))


def check_model_magic(sources: Iterable[PythonSource]) -> Iterator[Finding]:
    for source in sources:
        if source.path.parts[0] not in {"runtime", "codegen", "passes", "abi"}:
            continue
        for node in _module_statements(source.tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                continue
            if node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            assigned = [part for target in targets for part in ast.walk(target)
                        if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)]
            integers = [part for part in ast.walk(node.value) if isinstance(part, ast.Constant)
                        and type(part.value) is int]
            for part in assigned:
                if part.id == "EXPECTED_KERNEL_COUNT" or integers and _LAYER_TABLE.fullmatch(part.id):
                    yield source.finding(MODEL_MAGIC, part.lineno, f"Hardcoded model constant {part.id}")
            for part in integers:
                value = part.value
                if value >= 1 << 24 and value & (value - 1) and value % (1 << 20):
                    if part is node.value and len(assigned) == 1 and _format_signature(assigned[0].id, value):
                        continue
                    yield source.finding(MODEL_MAGIC, part.lineno, f"Hardcoded byte offset {value}")


def _format_signature(name: str, value: int) -> bool:
    if not name.endswith("_MAGIC") or value.bit_length() > 64:
        return False
    # Native file headers sometimes encode a printable ASCII tag as a literal integer.
    return all(32 <= byte <= 126 for byte in value.to_bytes((value.bit_length() + 7) // 8, "big"))


def check_opaque_artifacts(paths: Iterable[Path]) -> Iterator[Finding]:
    for path in paths:
        # Strip both extensions from templates such as kernel.py.jinja.
        stem = path.with_suffix("").stem if path.suffix == ".jinja" else path.stem
        in_adapter = path.parts[0] == "runtime" or any(map(_adapter_directory, path.parts[:-1]))
        in_kernels = path.is_relative_to("codegen/triton/kernels") and path.suffix == ".jinja"
        if (_RUN_STEM.search(stem) or in_adapter and _ADAPTER_STEM.fullmatch(stem)
                or in_kernels and _VARIANT_STEM.search(stem)):
            yield Finding(
                OPAQUE_ARTIFACTS, (SOURCE_DIRECTORY / path).as_posix(), 1, "Opaque run or adapter name",
            )


def _uses_render_calls(node: ast.AST) -> bool:
    return any(
        name_of(part) == "render_calls" or isinstance(part, ast.Constant) and part.value == "render_calls"
        for part in ast.walk(node)
    )


def _has_generated_marker(node: ast.AST, aliases: set[str]) -> bool:
    return any(
        isinstance(part, ast.Constant) and isinstance(part.value, str) and "_call_" in part.value
        or isinstance(part, ast.Name) and part.id in aliases
        for part in ast.walk(node)
    )


def _matches_generated_symbol(node: ast.AST, aliases: set[str]) -> bool:
    if isinstance(node, ast.Call):
        if name_of(node.func) not in _SYMBOL_MATCH:
            return False
    elif not isinstance(node, ast.Compare):
        return False
    return _has_generated_marker(node, aliases)


def _rewrites_render_calls(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        return (isinstance(node.func, ast.Attribute) and node.func.attr in _LIST_MUTATION
                and _uses_render_calls(node.func.value))
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return _uses_render_calls(node)
    return False


def check_post_codegen_fusion(sources: Iterable[PythonSource]) -> Iterator[Finding]:
    for source in sources:
        if source.path.parts[0] != "codegen":
            continue
        nodes = tuple(ast.walk(source.tree))
        markers = {
            target.id for node in nodes
            if isinstance(node, ast.Assign) and _has_generated_marker(node.value, set())
            for target in node.targets if isinstance(target, ast.Name)
        }
        fusion_module = source.path.stem.endswith(("_fusion", "fusions"))
        for node in nodes:
            callee = name_of(node.func) if isinstance(node, ast.Call) else None
            if (callee is not None and _FUSION_PASS.fullmatch(callee)
                    or callee == "fuse_calls" and _uses_render_calls(node)
                    or fusion_module and isinstance(node, _FUNCTIONS) and node.name == "fuse_calls"
                    or isinstance(node, _FUNCTIONS) and _FUSION_PASS.fullmatch(node.name)
                    or _matches_generated_symbol(node, markers) or _rewrites_render_calls(node)):
                yield source.finding(POST_CODEGEN_FUSION, node.lineno, "Move call-list fusion into an IR pass")


def check_no_tir_fusion(sources: Iterable[PythonSource]) -> Iterator[Finding]:
    """Forbid TIR-stage graph fusion; fusion belongs in high-level IR (builtin.fused_region)."""
    for source in sources:
        if source.path.parts[0] == "lint":
            continue
        in_tir_passes = source.path.parts[:2] == ("passes", "tir")
        in_codegen_or_targets = source.path.parts[0] in {"codegen", "targets"}
        stem = source.path.stem
        if (in_tir_passes or in_codegen_or_targets) and (
            stem.startswith("fuse_") or stem.endswith(("_fusion", "_fusions"))
        ):
            yield source.finding(
                NO_TIR_FUSION, 1,
                "TIR/codegen/target fusion pass is forbidden; form builtin.fused_region in high-level IR",
            )
        for node in ast.walk(source.tree):
            if (
                isinstance(node, _FUNCTIONS) and node.name == "rewrite_lowered_tir"
                or isinstance(node, ast.Constant) and node.value == "rewrite_lowered_tir"
                or isinstance(node, ast.Attribute) and node.attr == "rewrite_lowered_tir"
                or isinstance(node, ast.Name) and node.id == "rewrite_lowered_tir"
            ):
                yield source.finding(
                    NO_TIR_FUSION, node.lineno,
                    "rewrite_lowered_tir is forbidden; TIR only performs 1-to-1 kernel selection and lowering",
                )
            elif in_tir_passes and isinstance(node, _FUNCTIONS) and (
                node.name.startswith(("fuse_", "_fuse_")) or node.name.endswith(("_fusion", "_fusions"))
            ):
                yield source.finding(
                    NO_TIR_FUSION, node.lineno,
                    f"TIR-stage fusion function {node.name!r} is forbidden; move fusion to high-level IR",
                )
            elif in_codegen_or_targets and isinstance(node, _FUNCTIONS) and (
                node.name.startswith("fuse_") or node.name.endswith(("_fusion", "_fusions"))
            ):
                yield source.finding(
                    NO_TIR_FUSION, node.lineno,
                    f"Codegen/target fusion function {node.name!r} is forbidden; move fusion to high-level IR",
                )
            elif in_tir_passes and isinstance(node, ast.Compare):
                # Forbid passes/tir/ from matching tir.kernel candidates to rewrite/fuse kernels.
                lits = {
                    part.value for part in ast.walk(node)
                    if isinstance(part, ast.Constant) and isinstance(part.value, str)
                }
                if (
                    "tir.kernel" in lits
                    and any(isinstance(p, ast.Constant) and p.value == "candidate" for p in ast.walk(source.tree))
                    and any(isinstance(p, ast.Call) and name_of(p.func) == "replace" for p in ast.walk(source.tree))
                    and any(
                        isinstance(p, ast.Dict)
                        and any(isinstance(k, ast.Constant) and k.value == "candidate" for k in p.keys)
                        for p in ast.walk(source.tree)
                    )
                ):
                    yield source.finding(
                        NO_TIR_FUSION, node.lineno,
                        "Rewriting tir.kernel candidates in passes/tir is forbidden; use high-level IR fusion",
                    )


def check_ftt_boundary(paths: Iterable[Path]) -> Iterator[Finding]:
    for path in paths:
        if (path.is_relative_to(FTT_ARCH) and len(path.parts) > len(FTT_ARCH.parts) + 1
                and not any(fnmatchcase(path.name, pattern) for pattern in _FTT_HEADERS)):
            yield Finding(FTT_BOUNDARY, (SOURCE_DIRECTORY / path).as_posix(), 1, "Expected an ISA-binding header")


_TILE_BINDING_KEYS = frozenset({
    "tile_m", "tile_n", "tile_k", "tile_kv", "k_tile", "block_size", "bd_out", "conv_bm", "conv_bn", "conv_bk",
})


def _has_large_int_literal(node: ast.AST) -> bool:
    return any(isinstance(p, ast.Constant) and type(p.value) is int and p.value >= 16 for p in ast.walk(node))


def _is_hardcoded_tile_clamp(value: ast.AST) -> bool:
    return (
        isinstance(value, ast.Call)
        and name_of(value.func) == "min"
        and any(isinstance(arg, ast.Constant) and type(arg.value) is int and arg.value >= 16 for arg in value.args)
    )


def check_binding_schedule_hardcodes(source: PythonSource, rule: str) -> Iterator[Finding]:
    """Forbid hardcoded shape-threshold tile/schedule choices in Triton family bindings."""
    parts = source.path.parts
    if parts[:3] != ("codegen", "triton", "families") or "platforms" in parts:
        return
    if source.path.name == "legacy_cost_estimates.py":
        return
    in_bindings = "bindings" in parts
    if not in_bindings and len(parts) != 4:
        return
    for fn in ast.walk(source.tree):
        if not isinstance(fn, _FUNCTIONS):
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
