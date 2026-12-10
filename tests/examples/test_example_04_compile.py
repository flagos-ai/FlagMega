# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import runpy
import subprocess
import sys
from pathlib import Path


EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "04-qwen4-35b-a3b-iq4"
    / "nvidia-h800"
)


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
