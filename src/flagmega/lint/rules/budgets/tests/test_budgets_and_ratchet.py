# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for budget caps and monotonic debt-ledger ratchet rules."""

import subprocess

import pytest

from flagmega.lint import evaluate_lint_gate

SOURCE = "src/flagmega/"
FTT_ARCH = "src/ftt/include/ftt/arch/"
LEDGER = '[meta]\nschema = "flagmega.debt-ledger/v1"\n'
SIZE = "budget/file-and-dir-size"
SURFACE = "budget/core-surface-cap"
RATCHET = "ratchet/debt-ledger-monotonic"
PURITY = "arch/abi-and-core-purity"


def write(root, path, source):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(source, encoding="utf-8")
    return file


def findings(root, *rules, **options):
    report = evaluate_lint_gate(root, rules=rules, **options)
    assert report["rules"] == list(rules)
    return report["findings"]


@pytest.mark.parametrize(("path", "limit"), [
    ("ir/large.py", 500), ("compiler/core/codegen/cpp/large.h", 600), ("compiler/core/codegen/cpp/large.hpp", 600),
    ("compiler/core/codegen/triton/large.py.jinja", 250),
])
def test_file_size_includes_final_unterminated_line(tmp_path, path, limit):
    path = SOURCE + path
    write(tmp_path, path + ".pyi", "# line\n" * 1000)
    write(tmp_path, path, "# line\n" * limit)
    assert findings(tmp_path, SIZE) == []
    write(tmp_path, path, "# line\n" * limit + "# final line")
    result = findings(tmp_path, SIZE)
    assert len(result) == 1
    assert result[0]["path"] == path
    assert f"{limit + 1} LOC" in result[0]["message"]


def test_vendor_size_is_recursive(tmp_path):
    (tmp_path / SOURCE).mkdir(parents=True, exist_ok=True)
    vendor = FTT_ARCH + "hexagon"
    for i in range(10):
        write(tmp_path, f"{vendor}/detail/header_{i}.h", "\n" * 500)
    assert findings(tmp_path, SIZE) == []
    write(tmp_path, f"{vendor}/arch_types.h", "\n")
    result = findings(tmp_path, SIZE)
    assert len(result) == 1
    assert result[0]["path"] == vendor
    assert "5001 LOC" in result[0]["message"]


def test_legacy_purity_exemption_cannot_hide_additional_leaks(tmp_path):
    path = SOURCE + "abi/probe.py"
    write(tmp_path, path, 'selector = "sm120"\n')
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + f'\n[exemptions."{PURITY}"]\nfiles = ["{path}"]\n'
          f'[exemptions."{PURITY}".occurrences]\n"{path}" = {{ "Core or ABI vocabulary: sm120" = 1 }}\n')
    assert findings(tmp_path, PURITY, RATCHET) == []
    write(tmp_path, path, 'selector = "sm120"\nnew_selector = "sm120"\nmodel = "qwen"\n')
    assert [item["line"] for item in findings(tmp_path, PURITY, RATCHET)] == [2, 3]
    write(tmp_path, path, 'model = "qwen"\n')
    assert "tighten occurrences" in findings(tmp_path, RATCHET)[0]["message"]


@pytest.mark.parametrize(("key", "path", "unit", "cap"), [
    ("max_op_definitions", "ir/probe.py", '@op_definition("probe.op")\nclass Op: pass\n', 85),
    ("max_nn_op_definitions", "compiler/core/dialects/probe.py", '@op_definition(name="custom.op", namespace="nn")\n'
     'class Op: pass\n', 22),
    ("max_stages", "compiler/core/stages.py", 'register_stage(Stage("probe"))\n', 14),
    ("max_target_methods", "contracts/target.py", "    def method{index}(self): ...\n", 10),
    ("max_jinja_templates", "compiler/core/codegen/{index}.jinja", "", 110),
])
def test_surface_caps_and_exact_ceilings(tmp_path, key, path, unit, cap):
    def populate(count):
        if "{index}" in path:
            for index in range(count):
                write(tmp_path, SOURCE + path.format(index=index), unit)
        elif "{index}" in unit:
            write(tmp_path, SOURCE + path, "class Target:\n    @property\n"
                  + "".join(unit.format(index=index) for index in range(count)))
        else:
            write(tmp_path, SOURCE + path, unit * count)

    populate(cap)
    assert findings(tmp_path, SURFACE) == []
    populate(cap + 1)
    assert [key in item["message"] for item in findings(tmp_path, SURFACE)] == [True]
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + f"\n[budgets]\n{key} = {cap + 1}\n")
    assert findings(tmp_path, SURFACE, RATCHET) == []
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + f"\n[budgets]\n{key} = {cap + 2}\n")
    assert "stale budget" in findings(tmp_path, SURFACE)[0]["message"]


def test_size_ratchet_detects_growth_and_stale_exemption(tmp_path):
    path = SOURCE + "ir/large.py"
    ledger = LEDGER + f'\n[exemptions."{SIZE}"]\n"{path}" = 501\n'
    write(tmp_path, "ci/debt-ledger.toml", ledger)
    write(tmp_path, path, "\n" * 501)
    assert findings(tmp_path, SIZE, RATCHET) == []
    write(tmp_path, path, "\n" * 502)
    result = findings(tmp_path, RATCHET)
    assert result[0]["path"] == path
    assert "502 LOC" in result[0]["message"] and "501" in result[0]["message"]
    assert findings(tmp_path, SIZE)
    write(tmp_path, path, "\n" * 500)
    assert "stale debt-ledger entry" in findings(tmp_path, RATCHET)[0]["message"]


def test_rule_exemption_must_match_live_debt(tmp_path):
    (tmp_path / SOURCE).mkdir(parents=True, exist_ok=True)
    rule = "arch/ftt-arch-boundary"
    path = FTT_ARCH + "hexagon/moe_hvx.h"
    ledger = LEDGER + f'\n[exemptions."{rule}"]\nfiles = ["{path}"]\n'
    file = write(tmp_path, path, "")
    write(tmp_path, "ci/debt-ledger.toml", ledger)
    assert findings(tmp_path, rule, RATCHET) == []
    file.unlink()
    assert "stale debt-ledger entry" in findings(tmp_path, RATCHET)[0]["message"]
    file = write(tmp_path, FTT_ARCH + "hexagon/primitive_ops.h", "")
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + f'\n[exemptions."{rule}"]\nfiles = ["{file.relative_to(tmp_path)}"]\n')
    assert "stale debt-ledger entry" in findings(tmp_path, RATCHET)[0]["message"]


def test_glob_exemption_and_new_violation(tmp_path):
    rule = "arch/no-runtime-kernels"
    write(tmp_path, SOURCE + "runtime/kernels/work.py", "")
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + f'\n[exemptions."{rule}"]\n'
          f'files = ["{SOURCE}runtime/kernels/*.py"]\n')
    assert findings(tmp_path, rule, RATCHET) == []
    write(tmp_path, SOURCE + "runtime/adapters/work.c", "")
    assert len(findings(tmp_path, rule)) == 1


@pytest.mark.parametrize("invalid", [
    'schema = "unknown"', LEDGER + '\n[budgets]\nmax_stages = true',
    LEDGER + '\n[exemptions."arch/misspelt"]\nfiles = []',
    LEDGER + f'\n[exemptions."{SIZE}"]\n"../foreign.py" = 501',
    "[bad-toml",
])
def test_ledger_schema_rejects_invalid_input(tmp_path, invalid):
    write(tmp_path, SOURCE + "ir/probe.py", "")
    write(tmp_path, "ci/debt-ledger.toml", invalid)
    assert findings(tmp_path, RATCHET)


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_ratchet_compares_against_previous_ledger(tmp_path, monkeypatch):
    git(tmp_path, "init")
    first = SOURCE + "ir/first.py"
    second = SOURCE + "ir/second.py"
    ledger = f'\n[exemptions."{SIZE}"]\n"{first}" = '
    write(tmp_path, first, "\n" * 501)
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + "[budgets]\nmax_stages = 0\n" + ledger + "501\n")
    git(tmp_path, "add", ".")
    tree = subprocess.check_output(["git", "-C", str(tmp_path), "write-tree"], text=True).strip()
    monkeypatch.setenv("FLAGMEGA_DEBT_BASE_REF", tree)
    assert findings(tmp_path, SIZE, RATCHET) == []

    write(tmp_path, first, "\n" * 502)
    write(tmp_path, second, "\n" * 501)
    write(tmp_path, SOURCE + "compiler/core/stages.py", "register_stage(Stage('added'))")
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + "[budgets]\nmax_stages = 1\n" + ledger
          + f'502\n"{second}" = 501\n')
    assert findings(tmp_path, SIZE, SURFACE) == []
    result = findings(tmp_path, RATCHET, changed_only=True)
    assert len(result) == 3


def test_changed_only_reports_directory_and_global_budget_findings(tmp_path):
    git(tmp_path, "init")
    vendor = FTT_ARCH + "hexagon"
    for i in range(10):
        write(tmp_path, f"{vendor}/header_{i}.h", "\n" * 500)
    write(tmp_path, f"{vendor}/arch_types.h", "\n")
    write(tmp_path, SOURCE + "ir/probe.py", '@op_definition("nn.probe")\nclass Op: pass\n' * 23)
    result = findings(tmp_path, SIZE, SURFACE, changed_only=True)
    assert [item["rule"] for item in result] == [SURFACE, SIZE]
