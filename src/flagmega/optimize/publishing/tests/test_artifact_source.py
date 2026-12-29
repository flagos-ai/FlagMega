# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Triton multi-program artifact publication source assembly."""

from __future__ import annotations

import ast
from pathlib import Path

from flagmega.optimize.publishing.artifacts.source import _read_triton_publication_source


def test_read_triton_publication_source_preserves_full_program_tables_across_program_sources(
    tmp_path: Path,
) -> None:
    programs_dir = tmp_path / "program_sources"
    programs_dir.mkdir()
    (programs_dir / "p0.py").write_text(
        "FLAGMEGA_KERNEL_PROGRAMS = [{'symbol': 'inv_0', 'entry_symbol': 'p0'}]\n"
        "def _flagmega_build_p0():\n    return None\n"
        "p0 = _flagmega_build_p0()\n",
        encoding="utf-8",
    )
    (programs_dir / "p1.py").write_text(
        "FLAGMEGA_KERNEL_PROGRAMS = [{'symbol': 'inv_1', 'entry_symbol': 'p1'}]\n"
        "def _flagmega_build_p1():\n    return None\n"
        "p1 = _flagmega_build_p1()\n",
        encoding="utf-8",
    )
    manifest = {
        "codegen_backend": "triton",
        "codegen": {
            "program_sources": [
                {"source": "program_sources/p0.py"},
                {"source": "program_sources/p1.py"},
            ],
            "kernels": [
                {"symbol": "inv_0", "entry_symbol": "p0"},
                {"symbol": "inv_1", "entry_symbol": "p1"},
            ],
            "program_execution": {"schema": "flagmega.structured-program-execution/v1", "entry": "main", "functions": []},
            "function_offset_tables": [{"name": "_offsets", "dtype": "int64", "values": [0]}],
        },
    }

    combined = _read_triton_publication_source(
        tmp_path, manifest, None, Path("generated/generated_kernels.py"),
    ).decode("utf-8")
    tree = ast.parse(combined)
    assignments = {
        target.id: ast.literal_eval(stmt.value)
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        for target in stmt.targets
        if isinstance(target, ast.Name)
        and target.id in {"FLAGMEGA_KERNEL_PROGRAMS", "FLAGMEGA_PROGRAM_EXECUTION", "FLAGMEGA_FUNCTION_OFFSET_TABLES"}
    }
    assert [item["symbol"] for item in assignments["FLAGMEGA_KERNEL_PROGRAMS"]] == ["inv_0", "inv_1"]
    assert assignments["FLAGMEGA_PROGRAM_EXECUTION"]["entry"] == "main"
    assert assignments["FLAGMEGA_FUNCTION_OFFSET_TABLES"][0]["values"] == [0]
