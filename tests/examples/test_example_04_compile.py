# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib
import runpy
import subprocess
import sys
from pathlib import Path

from flagmega.optimize.artifacts import verify_published


EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "04-qwen4-35b-a3b-iq4"
    / "nvidia-h800"
)


def test_h800_publication_matches_the_measured_artifact():
    assert verify_published(
        EXAMPLE / "artifacts",
        expected_best_sha256="26aa8ea8dc4b9911446c8b91f78adc42b1062a1f736efe39b492411a7ea78869",
        allow_superseded=True,
    ) == []


def test_h800_published_kernel_helper_imports_resolve():
    path = EXAMPLE / "artifacts/generated/generated_kernels.py"
    imports = [
        node for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path)))
        if isinstance(node, ast.ImportFrom) and node.level == 0
        and node.module and node.module.startswith("flagmega.")
    ]
    assert imports
    for node in imports:
        module = importlib.import_module(node.module)
        for symbol in node.names:
            assert getattr(module, symbol.name) is not None, (node.module, symbol.name)


def test_perf_case_prefers_the_local_job_directory_and_falls_back_to_legacy(tmp_path):
    script = runpy.run_path(str(EXAMPLE / "tools/perf_case.py"))
    default_cases_path = script["default_cases_path"]
    assert script["DEFAULT_CASES"] == default_cases_path()

    pinned_cases = Path("optimize/jobs/j1796672432-c722/cases.json")
    local_cases = tmp_path / ".local" / pinned_cases
    legacy_cases = tmp_path / pinned_cases
    assert default_cases_path(tmp_path) == local_cases

    legacy_cases.parent.mkdir(parents=True)
    legacy_cases.touch()
    assert default_cases_path(tmp_path) == legacy_cases

    local_cases.parent.mkdir(parents=True)
    local_cases.touch()
    assert default_cases_path(tmp_path) == local_cases


def test_propose_tir_starts_from_published_ir_and_propagates_review_required(monkeypatch, tmp_path):
    script = EXAMPLE / "compile.py"
    checkpoint = tmp_path / "model.gguf"
    output = tmp_path / "artifact"
    monkeypatch.setattr(sys, "argv", [str(script), "--checkpoint", str(checkpoint), "--output", str(output)])
    commands = []

    def run(command, **kwargs):
        commands.append(command[3:])
        return subprocess.CompletedProcess(command, returncode=30)

    monkeypatch.setattr(subprocess, "run", run)

    assert runpy.run_path(str(script))["main"]() == 30
    assert len(commands) == 1
    [command] = commands
    assert command[0] == "compile"
    assert command[command.index("--input") + 1] == str(
        EXAMPLE / "artifacts" / "ir" / "unused_functions_removed" / "final.py"
    )
    assert command[command.index("--stop-after") + 1] == "propose-tir"
    assert "--model" not in command
    assert "--checkpoint" not in command
    assert "--placement" not in command
