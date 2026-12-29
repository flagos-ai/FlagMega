# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the lint core registry, lazy context, and unified runner."""

from __future__ import annotations

import pytest

from flagmega.lint import DEFAULT_REGISTRY, PACKS, RULES
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.core.runner import evaluate_lint_gate
from flagmega.lint.core.sources import Finding


def test_default_registry_preserves_canonical_rules_and_packs():
    assert PACKS == ("arch", "taxonomy", "static", "style", "budget", "ratchet")
    assert len(RULES) == 32
    assert DEFAULT_REGISTRY.rule_ids() == RULES
    assert DEFAULT_REGISTRY.pack_names() == PACKS


def test_registry_rejects_duplicates_and_pack_mismatch():
    reg = RuleRegistry()
    reg.register(LintRule("demo/one", "demo", lambda _ctx: iter(())))
    with pytest.raises(ValueError, match="Duplicate lint rule id"):
        reg.register(LintRule("demo/one", "demo", lambda _ctx: iter(())))
    with pytest.raises(ValueError, match="must start with pack prefix"):
        reg.register(LintRule("other/two", "demo", lambda _ctx: iter(())))


def test_runner_keeps_python_parsing_lazy_when_rules_do_not_read_sources(tmp_path):
    bad_py = tmp_path / "src/flagmega/ir/broken.py"
    bad_py.parent.mkdir(parents=True)
    bad_py.write_text("def broken(:\n", encoding="utf-8")

    reg = RuleRegistry()
    reg.register(LintRule("pathonly/ok", "pathonly", lambda ctx: (
        Finding("pathonly/ok", p.as_posix(), 1, "seen") for p in ctx.paths if False
    )))
    report = evaluate_lint_gate(tmp_path, registry=reg)
    assert report["ok"] is True
    assert report["findings"] == []

    reg_py = RuleRegistry()
    reg_py.register(LintRule("py/ok", "py", lambda ctx: (
        Finding("py/ok", name, 1, "seen") for name in ctx.sources if False
    )))
    report_py = evaluate_lint_gate(tmp_path, registry=reg_py)
    assert report_py["ok"] is False
    assert report_py["findings"][0]["rule"] == "static/safety"
    assert report_py["findings"][0]["path"] == "src/flagmega/ir/broken.py"


def test_lint_context_collects_paths_without_colocated_tests(tmp_path):
    (tmp_path / "src/flagmega/demo/mod.py").parent.mkdir(parents=True)
    (tmp_path / "src/flagmega/demo/mod.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "src/flagmega/demo/tests").mkdir(parents=True)
    (tmp_path / "src/flagmega/demo/tests/test_mod.py").write_text("def test_x(): pass\n", encoding="utf-8")

    ctx = LintContext(repo_root=tmp_path, selected_rules=(), changed=set())
    assert [p.as_posix() for p in ctx.paths] == ["demo/mod.py"]
    assert list(ctx.sources.keys()) == ["flagmega.demo.mod"]
