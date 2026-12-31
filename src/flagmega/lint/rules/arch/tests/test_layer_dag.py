# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production layer policy, including imports in lazy scopes."""

from pathlib import Path

from flagmega.lint import evaluate_lint_gate
from flagmega.lint.core.sources import PythonSource
from flagmega.lint.rules.arch.layers import LAYER_DAG, classify_module, rule_violation

REPO = Path(__file__).resolve().parents[6]
KNOWN_LEGACY_VIOLATIONS = frozenset()


def test_layer_dag_has_no_legacy_violations():
    assert KNOWN_LEGACY_VIOLATIONS == frozenset()
    assert classify_module("flagmega.cli_schema") == ("L0", "cli_schema")
    assert classify_module("flagmega.lint") == ("L6", "lint")
    assert classify_module("flagmega.query.graph") == ("L6", "query")
    assert rule_violation(
        "flagmega.artifacts.readonly.materialize",
        "flagmega.compiler.core.evaluator.backends.numpy_backend",
    ) == "plugin-isolation"
    assert rule_violation(
        "flagmega.artifacts.package.writer",
        "flagmega.compiler.core.diagnostics",
    ) == "plugin-isolation"
    evidence = evaluate_lint_gate(REPO, rules=(LAYER_DAG,))
    assert evidence["ok"], evidence["findings"]


def test_import_scanner_includes_relative_lazy_and_type_checking_imports(tmp_path):
    source_root = tmp_path / "flagmega"
    comp = source_root / "compiler" / "core"
    comp.mkdir(parents=True)
    path = comp / "sample.py"
    path.write_text("""
if TYPE_CHECKING:
    from flagmega.compiler.core import importer
def method():
    from . import rewrite
    import flagmega.compiler.core.passes.core.rewriter
""", encoding="utf-8")
    source = PythonSource.read(path, source_root)
    modules = {"flagmega.compiler.core.importer", "flagmega.compiler.core.rewrite"}
    assert {edge.resolve(modules) for edge in source.imports} == {
        "flagmega.compiler.core.importer", "flagmega.compiler.core.rewrite", "flagmega.compiler.core.passes.core.rewriter",
    }
