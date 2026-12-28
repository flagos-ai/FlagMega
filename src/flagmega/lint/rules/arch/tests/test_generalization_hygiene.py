# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Colocated tests for the arch/generalization-hygiene lint rule."""

from __future__ import annotations

from pathlib import Path

import pytest

from flagmega.lint import evaluate_lint_gate
from flagmega.lint.rules.arch.generalization import GENERALIZATION_HYGIENE, scan_source_hygiene

REPO = Path(__file__).resolve().parents[6]


@pytest.mark.parametrize("suffix", [".py", ".py.jinja"])
def test_hygiene_reports_new_source_even_in_legacy_mode(tmp_path, suffix):
    source = tmp_path / ("src/flagmega/compiler/targets/fresh" + suffix)
    source.parent.mkdir(parents=True)
    source.write_text('project_r047 = "qwen3 decode_linear_gguf_1"\nquotient = value // 36\n')
    importer = tmp_path / "src/flagmega/compiler/importer/compat.py"
    importer.parent.mkdir()
    importer.write_text(source.read_text())

    result = scan_source_hygiene(tmp_path)
    assert not result["ok"]
    assert {finding["rule"] for finding in result["violations"]} == {
        "gen/no-experiment-round-id", "gen/no-model-or-node-id-leak", "gen/no-hardcoded-sm-divisor",
    }
    assert {finding["path"] for finding in result["violations"]} == {source.relative_to(tmp_path).as_posix()}

    report = evaluate_lint_gate(tmp_path, rules=(GENERALIZATION_HYGIENE,))
    assert not report["ok"]
    assert {item["path"] for item in report["findings"]} == {source.relative_to(tmp_path).as_posix()}


def test_frozen_wire_literals_allow_only_the_exact_schema(tmp_path):
    from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import PERSISTENT_ROW_SCHEMA

    source = tmp_path / "src/flagmega/abi/formats/iq4_xs_q8_1/launch_recipes.py"
    source.parent.mkdir(parents=True)
    source.write_text(f"SCHEMA = {PERSISTENT_ROW_SCHEMA!r}\n")
    assert scan_source_hygiene(tmp_path)["ok"]
    assert not scan_source_hygiene(tmp_path, strict=True)["ok"]

    source.write_text(source.read_text() + '"r099"\n"r006-unrelated"\nvalue = rows // 36\n')
    assert {finding["match"] for finding in scan_source_hygiene(tmp_path)["violations"]} == {
        "r099", "r006", "// 36",
    }


def test_repo_passes_generalization_hygiene_lint_rule():
    report = evaluate_lint_gate(REPO, rules=(GENERALIZATION_HYGIENE,))
    assert report["ok"], report["findings"]
    assert not scan_source_hygiene(REPO, strict=True)["ok"]
