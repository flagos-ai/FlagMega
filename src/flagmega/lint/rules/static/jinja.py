# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static Jinja AST parsing and dependency validation."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.lint.core.ast_utils import template_logical_key
from flagmega.lint.core.cache import ParseCache
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding

if TYPE_CHECKING:
    from jinja2 import Environment, nodes

JINJA_AST = "static/jinja-ast"
_DYNAMIC_LOADS = {
    ("triton/module.py.jinja", "kernel_template"),
    ("triton/module.py.jinja", "entry_template"),
    ("triton/module.py.jinja", "scalar_parameters_template"),
    ("triton/entrypoints/call_graph.py.jinja", "launch_helpers_template"),
    ("triton/entrypoints/_call_graph_events.py.jinja", "scalar_parameters_template"),
    ("triton/entrypoints/elementwise.py.jinja", "kernel_template"),
    ("triton/kernels/attention/rotary_embedding/decode.py.jinja", "bounded_trig_template"),
    ("triton/kernels/attention/update_paged_attention_kv_cache/decode.py.jinja", "pack_int8_template"),
    ("triton/kernels/embedding/embedding/decode.py.jinja", "embedding_codebook_template"),
    ("triton/kernels/embedding/embedding/decode.py.jinja", "embedding_native_helpers_template"),
    ("triton/kernels/matmul/dense_matmul/_function.py.jinja", "prefill_body_template"),
    ("triton/kernels/quantized/block_fp8/_function.py.jinja", "native_gguf_activation_prologue"),
    ("triton/kernels/quantized/block_fp8/simt.py.jinja", "native_gguf_activation_prologue"),
    ("triton/kernels/quantized/matmul_glu/_function.py.jinja", "native_gguf_activation_prologue"),
    ("cpp/templates/module.cpp.jinja", "kernel_template"),
    ("cpp/templates/module.cpp.jinja", "entry_template"),
    ("cpp/templates/entrypoints/call_graph.cpp.jinja", "host_launch_template"),
    ("cpp/templates/shared/elementwise/elementwise.cpp.jinja", "elementwise_vector_template"),
    ("cpp/templates/shared/matmul/dense_gemv_payload.cpp.jinja", "sme_batches_template"),
    ("cpp/templates/shared/recurrent/causal_conv1d.cpp.jinja", "convolution_vector_template"),
}


def _template_references(expression: nodes.Expr) -> Iterator[tuple[str | None, str | None]]:
    from jinja2 import meta, nodes

    if isinstance(expression, nodes.Name):
        yield expression.name, None
    elif isinstance(expression, nodes.Filter) and expression.name == "default":
        yield from _template_references(expression.node)
        for fallback in expression.args:
            yield from _template_references(fallback)
    else:
        template = nodes.Template([nodes.Include(expression, True, False)])
        for reference in meta.find_referenced_templates(template):
            yield None, reference


def _template_parse(text: str, relative: Path, environment: Environment) -> list[list]:
    from jinja2 import nodes

    tree = environment.parse(text, filename=relative.as_posix())
    assignments = [
        [assignment.target.name, assignment.node.value]
        for assignment in tree.find_all(nodes.Assign)
        if isinstance(assignment.target, nodes.Name) and isinstance(assignment.node, nodes.Const)
        and isinstance(assignment.node.value, str)
    ]
    references = [
        [node.lineno, name, target]
        for node in tree.find_all((nodes.Include, nodes.Import, nodes.FromImport, nodes.Extends))
        for name, target in _template_references(node.template)
    ]
    return [assignments, references]


def _check_template(
    relative: Path,
    backend: str,
    logical: str,
    references: list,
    existing: set[tuple[str, str]],
    core_roots: Mapping[str, Path],
    assigned: Mapping[str, set[str]],
) -> Iterator[Finding]:
    dynamic_key = f"triton/{logical}" if backend == "triton" else f"cpp/templates/{logical}"
    core_root = core_roots[backend]
    for line, name, literal in references:
        targets = assigned.get(name, {None}) if name is not None else (literal,)
        for reference in targets:
            if reference is None:
                if (dynamic_key, name) not in _DYNAMIC_LOADS:
                    yield Finding(
                        JINJA_AST, relative.as_posix(), line,
                        "Template dependency cannot be resolved statically",
                    )
            else:
                normalized = os.path.normpath(reference).replace("\\", "/")
                resolved_core = (core_root / normalized).resolve()
                in_core = resolved_core.is_relative_to(core_root) and resolved_core.is_file()
                if normalized.startswith("..") or ((backend, normalized) not in existing and not in_core):
                    yield Finding(JINJA_AST, relative.as_posix(), line, f"Missing template {reference!r}")


def check_jinja(repo_root: Path) -> Iterator[Finding]:
    from jinja2 import Environment, TemplateSyntaxError

    source_root = repo_root / SOURCE_DIRECTORY
    core_roots = {
        "triton": (source_root / "compiler/core/codegen/triton").resolve(),
        "cpp": (source_root / "compiler/core/codegen/cpp/templates").resolve(),
    }
    roots = (source_root / "compiler/core/codegen", source_root / "compiler/ops")
    environment = Environment(extensions=("jinja2.ext.do",))
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    cache = ParseCache(repo_root, "jinja-ast", f"{version('jinja2')}:{digest}")
    templates = []
    existing: set[tuple[str, str]] = set()
    assigned: dict[str, dict[str, set[str]]] = {}
    for scan_root in roots:
        if not scan_root.is_dir():
            continue
        for path in sorted(scan_root.rglob("*.jinja")):
            source_rel = path.relative_to(source_root)
            key = template_logical_key(source_rel)
            if key is None:
                continue
            backend, logical = key
            existing.add((backend, logical))
            relative = path.relative_to(repo_root)
            try:
                text = path.read_text(encoding="utf-8")
                fingerprint, facts = cache.get(relative, text)
                if facts is None:
                    facts = _template_parse(text, relative, environment)
                    cache.put(relative, fingerprint, facts)
            except (OSError, UnicodeError, TemplateSyntaxError) as error:
                yield Finding(JINJA_AST, relative.as_posix(), getattr(error, "lineno", 1) or 1, str(error))
                continue
            assignments, references = facts
            templates.append((relative, backend, logical, references))
            names = assigned.setdefault(backend, {})
            for name, value in assignments:
                names.setdefault(name, set()).add(value)
    cache.save()
    for relative, backend, logical, references in templates:
        yield from _check_template(relative, backend, logical, references, existing, core_roots, assigned[backend])


def run_jinja(ctx: LintContext) -> Iterator[Finding]:
    yield from check_jinja(ctx.repo_root)


__all__ = ["JINJA_AST", "check_jinja", "run_jinja"]
