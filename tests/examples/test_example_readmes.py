# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only check that the example READMEs stay in sync with the real CLI.

Every fenced ``flagmega`` command an example README documents must be accepted
by ``flagmega.cli``'s own parser. No compiler runs and no device is needed; the
test fails when a command is renamed or a flag is removed without updating the
tutorial that documents it.
"""

from __future__ import annotations

import shlex
from pathlib import Path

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
