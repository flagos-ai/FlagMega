# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the example scripts and their documented commands.

Nothing here runs a compiler or needs a device. The checks keep the examples
honest: every Python file parses, every ``flagmega`` command in an example
README is accepted by the real CLI parser, and the scripted drivers expose
their command line without importing a checkpoint.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import flagmega.cli as cli

REPOSITORY = Path(__file__).resolve().parents[2]
EXAMPLES = REPOSITORY / "examples"


def _example_files(pattern: str) -> list[Path]:
    return sorted(
        path
        for path in EXAMPLES.rglob(pattern)
        if ".local" not in path.parts
    )


def _fenced_lines(markdown: str) -> list[str]:
    lines: list[str] = []
    fenced = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
        elif fenced:
            lines.append(line)
    return lines


def _documented_commands(markdown: str) -> list[list[str]]:
    lines = _fenced_lines(markdown)
    commands: list[list[str]] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        while line.endswith("\\") and index < len(lines):
            line = line[:-1].rstrip() + " " + lines[index].strip()
            index += 1
        if line.startswith("flagmega "):
            commands.append(shlex.split(line))
    return commands


def _load_script(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def test_every_example_python_file_parses() -> None:
    paths = _example_files("*.py")
    assert paths
    for path in paths:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")


def test_documented_flagmega_commands_are_accepted_by_the_cli() -> None:
    readmes = _example_files("README.md")
    assert readmes

    commands: list[tuple[Path, list[str]]] = []
    for readme in readmes:
        documented = _documented_commands(readme.read_text(encoding="utf-8"))
        commands.extend((readme, argv) for argv in documented)
    assert len(commands) >= 3

    parser = cli._parser()
    for readme, argv in commands:
        try:
            parser.parse_args(argv[1:])
        except SystemExit as error:
            pytest.fail(
                f"{readme.relative_to(REPOSITORY)} documents a command the "
                f"CLI rejects: {' '.join(argv)} (exit {error.code})"
            )


def test_example_02_context_length_parser() -> None:
    pytest.importorskip("torch")
    module = _load_script(
        "flagmega_example_02_run",
        EXAMPLES / "02-qwen3-1.7b-bf16" / "amd-rdna" / "run.py",
    )
    assert module._context_lengths("4096,1024,4096") == [1024, 4096]
    assert module._context_lengths(" 16 , 8 ") == [8, 16]
    for invalid in ("", "0", "-1", "1024,abc", ","):
        with pytest.raises(SystemExit):
            module._context_lengths(invalid)


@pytest.mark.parametrize(
    ("script", "needs_torch"),
    [
        (
            EXAMPLES / "02-qwen3-1.7b-bf16" / "amd-rdna" / "run.py",
            True,
        ),
        (
            EXAMPLES / "03-qwen3.8-27b-iq4" / "nvidia-rtx5060ti" / "compile.py",
            False,
        ),
    ],
    ids=["example-02-run", "example-03-compile"],
)
def test_example_driver_help_runs_without_a_device(
    script: Path, needs_torch: bool
) -> None:
    if needs_torch:
        pytest.importorskip("torch")
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["HIP_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=REPOSITORY,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout
