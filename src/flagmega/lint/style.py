# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run Ruff with the repository and extended coding style profiles."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from flagmega.lint.sources import SOURCE_DIRECTORY, Finding

STYLE = "style/ruff"
STRICT_SELECT = "F,E7,E501,B,PLE,I,UP,SIM,N,C90"
STRICT_CONF = "lint.mccabe.max-complexity=18"
_STRICT_DIRS = ("io", "contracts", "abi", "hosting", "lint")


def _run_ruff(
    executable: str, root: Path, paths: list[Path], *, strict: bool = False,
) -> Iterator[Finding]:
    if not paths:
        return
    args = [executable, "check", "--output-format", "json", "--no-fix"]
    if strict:
        args.extend(["--select", STRICT_SELECT, "--config", STRICT_CONF])
    result = subprocess.run(
        [*args, "--", *(str(path) for path in paths)], cwd=root, capture_output=True, text=True, check=False,
        timeout=30, env={"RAYON_NUM_THREADS": "4", **os.environ},
    )
    if result.returncode not in (0, 1):
        yield Finding(STYLE, "pyproject.toml", 1, result.stderr.strip() or "Ruff could not check this checkout")
        return
    for entry in json.loads(result.stdout):
        path = Path(entry["filename"]).relative_to(root)
        yield Finding(STYLE, path.as_posix(), entry["location"]["row"], f"{entry['code']} {entry['message']}")


def _new_style_findings(repo_root: Path, findings: Iterator[Finding]) -> Iterator[Finding]:
    # Freeze individual pre-Batch-5 diagnostics. Editing one line does not
    # grandfather the rest of its file or suppress additional occurrences.
    snapshot = Path(__file__).with_name("legacy_style.json")
    baseline = {path: Counter(values) for path, values in json.loads(snapshot.read_bytes()).items()}
    lines: dict[str, list[str]] = {}
    for finding in findings:
        allowed = baseline.get(finding.path)
        if allowed:
            if finding.path not in lines:
                lines[finding.path] = (repo_root / finding.path).read_text(encoding="utf-8").splitlines()
            code, _, _ = finding.message.partition(" ")
            file_lines = lines[finding.path]
            anchor = file_lines[finding.line - 1].strip() if 1 <= finding.line <= len(file_lines) else ""
            key = sha256(f"{code}\n{anchor}".encode()).hexdigest()[:20]
            if allowed[key]:
                allowed[key] -= 1
                continue
        yield finding


def check_style(repo_root: Path, changed: set[Path]) -> Iterator[Finding]:
    executable = shutil.which("ruff")
    if executable is None:
        yield Finding(STYLE, "pyproject.toml", 1, "Ruff is required. Install FlagMega with the test extra.")
        return
    core = [SOURCE_DIRECTORY / part for part in _STRICT_DIRS if (repo_root / SOURCE_DIRECTORY / part).is_dir()]
    other = sorted(path for path in changed
                   if path.suffix == ".py" and path.is_relative_to(SOURCE_DIRECTORY)
                   and not any(path.is_relative_to(directory) for directory in core))
    yield from _run_ruff(executable, repo_root, [SOURCE_DIRECTORY])
    strict = _run_ruff(executable, repo_root, [*core, *other], strict=True)
    yield from _new_style_findings(repo_root, strict)
