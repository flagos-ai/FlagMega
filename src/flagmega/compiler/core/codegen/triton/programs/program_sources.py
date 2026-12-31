# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render independently compiled program namespaces into separate files."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from flagmega.abi.programs.contracts import PROGRAM_SOURCE_LAYOUT
from flagmega.compiler.core.codegen.triton.programs.kernel_bundler import bundle_triton_kernel_imports
from flagmega.errors import CodegenError

# A target that launches one fixed tile grid runs the whole graph as device
# functions inside that grid, so a kernel may not index its work by
# ``tl.program_id(0)`` alone: every task range must be walked with
# ``tl.range(..., tl.num_programs(0))``.  These helpers only read the program id
# for a shard/mesh coordinate and never use it as a work index.
_TILE_GRID_STRIDE_ALLOWED = frozenset({
    "argmax_combine",
})


def _uses_unstrided_program_id(source: str) -> bool:
    return "tl.program_id(0)" in source and "tl.num_programs(0)" not in source


def tile_grid_stride_offenders(text: str) -> list[str]:
    """Return kernels that index work by program id without striding."""
    offenders: list[str] = []

    def check(name: str, rendered: str) -> None:
        if name.rsplit(".", 1)[-1] in _TILE_GRID_STRIDE_ALLOWED:
            return
        if _uses_unstrided_program_id(rendered):
            offenders.append(name)

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return offenders
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            check(node.name, ast.unparse(node))
        elif isinstance(node, ast.Assign) and any(
            getattr(target, "id", "") == "_FLAGMEGA_BUNDLED_KERNELS" for target in node.targets
        ):
            try:
                bundled = ast.literal_eval(node.value)
            except ValueError:
                continue
            if not isinstance(bundled, dict):
                continue
            for module, source in bundled.items():
                if not isinstance(source, str):
                    continue
                try:
                    module_tree = ast.parse(source)
                except SyntaxError:
                    continue
                for function in module_tree.body:
                    if isinstance(function, ast.FunctionDef):
                        check(f"{module.rsplit('.', 1)[-1]}.{function.name}", ast.unparse(function))
    return offenders


def _assert_tile_grid_strided(text: str, *, program: str) -> None:
    offenders = tile_grid_stride_offenders(text)
    if offenders:
        raise CodegenError(
            "Fixed tile-grid target (tile_grid_stride) renders kernels that index work by "
            f"tl.program_id(0) without striding: {', '.join(sorted(offenders))} (program {program!r}). "
            "Iterate the task range with tl.range(..., tl.num_programs(0))."
        )


def render_program_source_files(descriptor, renderer_version, render, destination):
    programs = descriptor.get("programs") or ()
    aliases = {program["symbol"]: program["entry_alias"] for program in programs
               if program.get("entry_alias")}
    records = []
    if not programs:
        programs = ({"symbol": descriptor["symbol"]},)
    for program in programs:
        symbol = program["symbol"]
        if not isinstance(symbol, str) or not symbol.isidentifier():
            raise CodegenError("Program source requires a valid entry symbol.")
        if program.get("entry_alias"):
            continue
        invocations = tuple(invocation for invocation in descriptor.get("kernels", ())
                            if invocation.get("entry_symbol", invocation["symbol"]) == symbol)
        if descriptor.get("programs"):
            # Each independent namespace carries only its own invocation records.
            context = {**descriptor, "programs": (program,), "kernels": list(invocations),
                       "source_invocations": invocations}
            text = render(context, renderer_version)
        else:
            text = render(descriptor, renderer_version)
        text = bundle_triton_kernel_imports(text)
        if descriptor.get("tile_grid_stride"):
            _assert_tile_grid_strided(text, program=symbol)
        # Repeated calls may also name a program alias. Its definition belongs
        # to the alias table, rather than being exported a second time.
        exports = tuple(dict.fromkeys((symbol, *(invocation["symbol"] for invocation in invocations
                                                if invocation["symbol"] not in aliases))))
        relative = f"program_sources/{symbol}.py"
        path = Path(destination) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        records.append({"symbol": symbol, "symbols": exports, "source": relative,
                        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()})
    return {"program_source_layout": PROGRAM_SOURCE_LAYOUT,
            "program_sources": records, "program_entry_aliases": aliases}
