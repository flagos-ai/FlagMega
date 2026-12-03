# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the compiler artifacts committed by example 03.

Example 03 keeps real compiler output under ``artifacts/``. These tests re-run
the parts that need no device: the Python IR checkpoint must load and verify at
its recorded stage, its committed ``.il`` dump must be byte-for-byte what the
printer derives from it, the bufferized TIR dump must record every selection
decision it applied, and the generated Triton package must parse with a
self-consistent program table. Nothing here compiles a kernel or touches a GPU.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest

import flagmega as fm
from flagmega.ir.printer import text_source

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "03-qwen3.8-27b-iq4"
    / "nvidia-rtx5060ti"
)
IR_CHECKPOINT = (
    EXAMPLE / "artifacts" / "ir" / "unused_functions_removed" / "final.py"
)
TEXT_IR = IR_CHECKPOINT.with_suffix(".il")
BUFFERIZED_TIR = EXAMPLE / "artifacts" / "ir" / "bufferized_tir" / "final.script"
GENERATED_KERNELS = EXAMPLE / "artifacts" / "generated" / "generated_kernels.py"

PROGRAM_KEYS = {
    "argument_bindings",
    "call_path",
    "calls",
    "data_placement",
    "dynamic_argument_indices",
    "entry_symbol",
    "execution_mesh",
    "grid",
    "invocation_kind",
    "maxnreg",
    "num_warps",
    "program_kind",
    "requires_grid_wide_sync",
    "symbol",
}
BINDING_KINDS = {"argument", "immediate", "pointer"}
PROGRAM_KINDS = {"ordinary", "persistent"}
MESH_KINDS = {"dynamic", "fixed"}
MESH_MAPPINGS = {"row_major", "x-fast"}
EXECUTION_SCHEMA = "flagmega.structured-program-execution/v1"
MESH_SCHEMA = "flagmega.execution-mesh/v1"
SELECTION_COUNTS = {
    "distribution": 39,
    "microkernel": 7,
    "tir": 58,
    "vectorization": 16,
}
DISTRIBUTION_POLICY = (
    "ntt-auto-distributed/v11(placements=yx=4x8/bb,"
    "split=pyntt-block-cyclic/v1(block_bytes=128))"
    "+q8-r003:eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4"
    "+r031-r017:392ac05de2a912993e3e13bd0b7362649aeabd89a2d448bf6ac8761cd26b6ea8"
)
SELECTION_POLICIES = {
    "distribution": DISTRIBUTION_POLICY,
    "microkernel": "pyntt-nvidia-sm120/v1",
    "tir": "pyntt-nvidia-sm120/v1",
    "vectorization": "ntt-auto-vectorize/v3(lane_bytes=16,max_axes=1)",
}
SELECTION_ORIGINS = {
    "distribution": "ortools-cp-sat",
    "microkernel": "default-policy",
    "tir": "default-policy",
    "vectorization": "default-policy",
}


def _top_level_assignments(tree: ast.Module) -> dict[str, ast.expr]:
    assignments: dict[str, ast.expr] = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name):
                assignments[target.id] = statement.value
    return assignments


def _table(assignments: dict[str, ast.expr], name: str) -> Any:
    if name not in assignments:
        raise AssertionError(f"{GENERATED_KERNELS.name} does not define {name}.")
    return ast.literal_eval(assignments[name])


def _is_emitted(symbol: str, assignments: set[str]) -> bool:
    # A logical program name is assigned directly, or expanded into one
    # assignment per independent namespace (``..._core``, ``..._prep``, ...).
    return symbol in assignments or any(
        name.startswith(f"{symbol}_") for name in assignments
    )


def _selection_records(source: str) -> list[tuple[str, str, str, str]]:
    # The bufferized dump ends with a ``// selections`` section recording the
    # compiler's decisions. Each entry is an ordinary ``T.Select`` call, so it
    # parses without executing any generated code.
    marker = "// selections"
    assert source.count(marker) == 1
    section = source.split(marker, 1)[1]
    records: list[tuple[str, str, str, str]] = []
    for line in section.splitlines():
        if not line.startswith("T.Select("):
            continue
        call = ast.parse(line, mode="eval").body
        assert isinstance(call, ast.Call)
        assert len(call.args) == 2
        point_id, candidate_id = (ast.literal_eval(arg) for arg in call.args)
        keywords = {
            keyword.arg: ast.literal_eval(keyword.value)
            for keyword in call.keywords
        }
        origin = keywords["origin"]
        policy = keywords["policy"]
        assert type(point_id) is str and point_id
        assert type(candidate_id) is str and candidate_id
        assert type(origin) is str and origin
        assert type(policy) is str and policy
        records.append((point_id, candidate_id, origin, policy))
    return records


@pytest.fixture(scope="module")
def generated_kernels() -> tuple[str, ast.Module, dict[str, Any]]:
    source = GENERATED_KERNELS.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(GENERATED_KERNELS))
    assignments = _top_level_assignments(tree)
    return source, tree, {
        "programs": _table(assignments, "FLAGMEGA_KERNEL_PROGRAMS"),
        "execution": _table(assignments, "FLAGMEGA_PROGRAM_EXECUTION"),
        "offsets": _table(assignments, "FLAGMEGA_FUNCTION_OFFSET_TABLES"),
    }


def test_ir_checkpoint_verifies_at_its_recorded_stage() -> None:
    # The checkpoint is tracked example content, so loading it is trusted.
    module = fm.load_module(
        IR_CHECKPOINT,
        expected_stage="unused_functions_removed",
        expected_dialect="high_level",
    )
    assert module.entry == "main"
    assert module.nodes
    assert module.functions


def test_committed_text_ir_matches_the_printer() -> None:
    module = fm.load_module(IR_CHECKPOINT)
    committed = TEXT_IR.read_text(encoding="utf-8")
    assert committed
    assert text_source(module) == committed


def test_bufferized_tir_dump_is_complete() -> None:
    source = BUFFERIZED_TIR.read_text(encoding="utf-8")
    header = source.splitlines()[0]
    assert re.fullmatch(
        r"// FlagMega bufferized_tir stage=bufferized_tir "
        r"semantic_hash=[0-9a-f]{64}",
        header,
    )
    assert source.count("T.KernelDef(") == 56


def test_bufferized_tir_records_every_selection_decision() -> None:
    source = BUFFERIZED_TIR.read_text(encoding="utf-8")
    records = _selection_records(source)
    assert len(records) == sum(SELECTION_COUNTS.values())
    assert len({point_id for point_id, *_ in records}) == len(records)

    counts = dict.fromkeys(SELECTION_COUNTS, 0)
    for point_id, candidate_id, origin, policy in records:
        kind = point_id.split(".", 1)[0]
        assert kind in SELECTION_COUNTS
        counts[kind] += 1
        assert candidate_id
        assert origin == SELECTION_ORIGINS[kind]
        assert policy == SELECTION_POLICIES[kind]
    assert counts == SELECTION_COUNTS

    # The tracked high-level checkpoint already fixes the 16 vectorization
    # choices; the bufferized dump must carry the same records unchanged.
    boundary = fm.load_module(IR_CHECKPOINT)
    assert len(boundary.selections) == SELECTION_COUNTS["vectorization"]
    assert {
        (record.point_id, record.candidate_id, record.origin, record.policy)
        for record in boundary.selections
    } <= set(records)

    # Every distribution choice targets the same yx=4x8/bb mesh.
    assert all(
        "mesh_yx_4x8_bb" in candidate_id
        for point_id, candidate_id, _, _ in records
        if point_id.startswith("distribution.")
    )


def test_generated_kernel_package_compiles(
    generated_kernels: tuple[str, ast.Module, dict[str, Any]],
) -> None:
    source, _, _ = generated_kernels
    compile(source, str(GENERATED_KERNELS), "exec")


def test_generated_kernel_program_table_is_self_consistent(
    generated_kernels: tuple[str, ast.Module, dict[str, Any]],
) -> None:
    _, tree, tables = generated_kernels
    programs = tables["programs"]
    assert len(programs) == 1173

    assignments = set(_top_level_assignments(tree))
    builders = {
        statement.name
        for statement in tree.body
        if isinstance(statement, ast.FunctionDef)
    }
    symbols = [program["symbol"] for program in programs]
    assert len(set(symbols)) == len(symbols)

    entries: set[str] = set()
    calls = 0
    for program in programs:
        assert PROGRAM_KEYS <= set(program)
        symbol = program["symbol"]
        entry = program["entry_symbol"]
        assert type(symbol) is str and symbol
        assert type(entry) is str and entry
        assert symbol in assignments
        assert program["program_kind"] in PROGRAM_KINDS
        assert program["invocation_kind"] == "program"
        assert type(program["requires_grid_wide_sync"]) is bool

        grid = program["grid"]
        assert isinstance(grid, list) and len(grid) == 3
        assert all(type(value) is int and value > 0 for value in grid)
        assert type(program["num_warps"]) is int and program["num_warps"] > 0
        assert type(program["maxnreg"]) is int and program["maxnreg"] > 0

        bindings = program["argument_bindings"]
        indices = program["dynamic_argument_indices"]
        assert isinstance(bindings, list)
        assert isinstance(indices, list)
        assert indices == sorted(set(indices))
        assert all(0 <= index < len(bindings) for index in indices)
        assert all(binding["kind"] in BINDING_KINDS for binding in bindings)

        call_path = program["call_path"]
        assert isinstance(call_path, list)
        assert all(type(step) is str for step in call_path)
        program_calls = program["calls"]
        assert isinstance(program_calls, list) and program_calls
        assert all(type(call) is str and call for call in program_calls)
        calls += len(program_calls)

        placement = program["data_placement"]
        assert isinstance(placement, dict)
        assert placement["hierarchy"]
        assert all(
            type(value) is int and value > 0
            for value in placement["hierarchy"]
        )

        mesh = program["execution_mesh"]
        assert mesh["schema"] == MESH_SCHEMA
        assert mesh["scope"] == "device"
        assert mesh["kind"] in MESH_KINDS
        if mesh["kind"] == "fixed":
            assert mesh["mapping"] in MESH_MAPPINGS
            assert isinstance(mesh["axes"], list) and mesh["axes"]
            assert all(
                type(value) is int and value > 0 for value in mesh["shape"]
            )
        entries.add(entry)

    assert calls == 1575
    assert entries
    assert entries <= assignments
    assert all(f"_flagmega_build_{entry}" in builders for entry in entries)


def test_generated_execution_and_offset_tables_are_coherent(
    generated_kernels: tuple[str, ast.Module, dict[str, Any]],
) -> None:
    _, tree, tables = generated_kernels
    assignments = set(_top_level_assignments(tree))

    execution = tables["execution"]
    assert execution["schema"] == EXECUTION_SCHEMA
    assert execution["entry"] == "main"
    functions = execution["functions"]
    assert isinstance(functions, list) and functions
    for function in functions:
        assert type(function["function"]) is str and function["function"]
        steps = function["steps"]
        assert isinstance(steps, list) and steps
        for step in steps:
            assert step["kind"] in {"program", "call"}
            if step["kind"] == "program":
                assert _is_emitted(step["symbol"], assignments)
            else:
                assert step["call"] and step["callee"]

    offsets = tables["offsets"]
    assert isinstance(offsets, list) and offsets
    for initializer in offsets:
        assert initializer["name"]
        assert initializer["dtype"] == "int64"
        values = initializer["values"]
        assert isinstance(values, list) and values
        assert all(type(value) is int for value in values)
