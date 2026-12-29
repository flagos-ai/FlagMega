# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from flagmega.cli import main
from flagmega.lint import evaluate_lint_gate

REPO = Path(__file__).resolve().parents[3]


def test_cli_clean(monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    assert not (REPO / "ci/debt-ledger.toml").exists()
    assert main(["lint", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == "flagmega.cli/v1"
    assert report["command"] == "lint"
    assert report["ok"] is True
    assert report["findings"] == []
    assert len(report["rules"]) == 32

    assert main(["lint", "--pack", "taxonomy", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["findings"] == []
    assert len(report["rules"]) == 7

    assert main(["lint", "--pack", "budget", "--pack", "ratchet", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["findings"] == []
    assert report["rules"] == [
        "budget/file-and-dir-size", "budget/core-surface-cap", "ratchet/debt-ledger-monotonic",
    ]


@pytest.mark.parametrize(
    ("path", "source", "rule", "message"),
    [
        ("ir/probe.py", "from flagmega.compiler.core.stages import stage_names\n", "arch/layer-dag", "upward-layer"),
        ("compiler/core/stages.py", 'if target == "sm90":\n    pass\n', "arch/core-purity", "sm90"),
        ("io/probe.py", "x = 1; y = 2\n", "style/ruff", "E702"),
        ("contracts/probe.py", "from typing import Protocol\nclass P(Protocol):\n    def work(self, x): ...\n",
         "static/stubs-and-types", "work"),
        ("compiler/core/codegen/triton/probe.jinja", '{% include "missing.jinja" %}',
         "static/jinja-ast", "missing.jinja"),
    ],
)
def test_lint_failure(tmp_path, monkeypatch, capsys, path, source, rule, message):
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text("# SPDX-License-Identifier: Apache-2.0\n" + source if file.suffix == ".py" else source)
    (tmp_path / "pyproject.toml").write_bytes((REPO / "pyproject.toml").read_bytes())
    monkeypatch.chdir(tmp_path)

    assert main(["lint", "--rule", rule, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["error"]["code"] == "lint_error"
    matches = [item for item in report["findings"] if message in item["message"]]
    assert matches
    assert all(item["rule"] == rule and item["path"] == f"src/flagmega/{path}" and item["line"] > 0
               for item in matches)


def test_jinja_accepts_a_symlinked_source_root(tmp_path):
    checkout = tmp_path / "checkout"
    source = tmp_path / "source"
    templates = source / "flagmega/compiler/core/codegen/triton"
    templates.mkdir(parents=True)
    checkout.mkdir()
    (checkout / "src").symlink_to(source, target_is_directory=True)
    (templates / "entry.jinja").write_text('{% include "fragment.jinja" %}')
    (templates / "fragment.jinja").write_text("body")

    result = evaluate_lint_gate(checkout, rules=("static/jinja-ast",))
    assert result["ok"], result["findings"]


@pytest.mark.parametrize(
    ("path", "source", "rule", "message"),
    [
        ("compiler/core/codegen/probe.py", '__import__("flagmega.compiler.core.codegen.triton.renderer")',
         "arch/layer-dag", "plugin-isolation"),
        ("compiler/core/codegen/probe.py",
         'import importlib as il\nil.import_module("flagmega.compiler.core.codegen.triton.renderer")',
         "arch/layer-dag", "plugin-isolation"),
        ("compiler/core/codegen/probe.py",
         'from importlib import import_module as load\nload(".triton.renderer", __package__)',
         "arch/plugin-isolation", "flagmega.compiler.core.codegen.triton.renderer"),
        ("runtime/probe.py", 'from importlib import import_module\nimport_module("flagmega.compiler.targets.ftt.ftt")',
         "arch/runtime-isolation", "flagmega.compiler.targets.ftt.ftt"),
        ("ir/probe.py", 'from importlib import import_module\nimport_module(f"flagmega.{name}")',
         "arch/layer-dag", "Dynamic import"),
        ("compiler/targets/probe.py", "target.for_module(module)", "arch/plugin-isolation", "target build context"),
        ("runtime/probe.py", "import sys as system\nsystem.meta_path.insert(0, finder)",
         "arch/module-hygiene", "Do not mutate sys.meta_path"),
        ("probe.py", "import sys\nsys.meta_path[:] = []", "arch/module-hygiene", "Do not mutate sys.meta_path"),
        ("_module_relocations.py", "", "arch/module-hygiene", "Module relocation hooks are forbidden"),
        ("abi/probe.py", "import triton.language", "arch/layer-dag", "abi-triton-dependency"),
        ("ir/probe.py", 'VARIANTS = {"initial": ("sm90",)}', "arch/core-purity", "sm90"),
        ("contracts/probe.py", "class Example:\n    sm90_catalog: str",
         "arch/core-purity", "sm90_catalog"),
    ],
)
def test_architecture_imports_and_declarations(tmp_path, path, source, rule, message):
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(source + "\n")
    result = evaluate_lint_gate(tmp_path, rules=(rule,))
    assert any(message in finding["message"] for finding in result["findings"])


def test_style_checks_unchanged_files_outside_former_strict_directories(tmp_path):
    from flagmega.lint.rules.style import ruff as style

    path = Path("src/flagmega/runtime/probe.py")
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text("message = " + repr("too long " * 15) + "\n")
    (tmp_path / "pyproject.toml").write_bytes((REPO / "pyproject.toml").read_bytes())

    findings = list(style.check_style(tmp_path, changed=set()))
    assert len(findings) == 1
    assert findings[0].path == path.as_posix()
    assert findings[0].line == 1
    assert findings[0].message.startswith("E501 ")


def test_style_has_no_legacy_baseline():
    assert not (REPO / "src/flagmega/lint/legacy_style.json").exists()


def test_layer_dag_reports_core_subpackage_cycle(tmp_path):
    root = tmp_path / "src" / "flagmega"
    for package, target in (("ir", "contracts"), ("contracts", "ir")):
        file = root / package / "probe.py"
        file.parent.mkdir(parents=True)
        file.write_text(f"import flagmega.{target}.probe\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/layer-dag",))
    assert any("Layer import cycle" in finding["message"] and "L1.ir" in finding["message"]
               and "L1.contracts" in finding["message"] for finding in result["findings"])


@pytest.mark.parametrize(
    ("rel_path", "content", "rule", "expected_fragment"),
    [
        ("compiler/core/codegen/triton/kernels/matmul/dense_matmul/platforms/corex/bi_v150/probe.py.jinja",
         "", "platform-vocab", "corex"),
        ("compiler/targets/unknown_vendor/x1/target.py", "", "platform-vocab", "unknown_vendor"),
        ("compiler/core/codegen/triton/families/bindings/norm/norm_sm120.py", "", "platform-placement", "sm120"),
        ("runtime/core/nvidia_helper.py", "", "platform-placement", "nvidia"),
        ("compiler/core/codegen/triton/families/bindings/norm/probe_renderer.py", "", "no-redundant-affix", "redundant"),
        ("compiler/core/evaluator/providers/probe_providers.py", "", "no-redundant-affix", "redundant"),
        ("compiler/core/codegen/triton/catalogs/norm/probe_implementations.py", "", "no-redundant-affix", "redundant"),
        ("compiler/targets/nvidia/sm120/sm120_policy.py", "", "no-redundant-affix", "redundant"),
        ("abi/formats/iq4_q8_extra.py", "", "dtype-vocab", "iq4_q8"),
        ("compiler/core/codegen/triton/kernels/quantized/block_fp8/_iq4_xs_probe.py.jinja", "", "dtype-vocab",
         "block_fp8"),
        ("abi/package", None, "max-flat-files", "21"),
        ("abi/package", None, "max-flat-files", "20"),
        ("compiler/core/codegen/triton/families/bindings/quantized/bad.cu", "", "file-extension-and-partials", ".cu"),
        ("ir/core/_private_helper.py", "", "file-extension-and-partials", "leading underscore"),
        ("compiler/core/codegen/triton/kernels/matmul/dense_matmul/README-extra.md", "",
         "file-extension-and-partials", "README.md"),
        ("compiler/core/codegen/triton/kernels/norm/norm_apply/_orphan_partial.py.jinja", "",
         "file-extension-and-partials", "unreferenced"),
        ("compiler/ops/fused/routed_widget.py", "", "transform-verb-prefix", "verb"),
        ("compiler/core/rewrite/algebraic/widget_rule.py", "", "transform-verb-prefix", "verb"),
    ],
)
def test_taxonomy_rules_reject_violations(tmp_path, rel_path, content, rule, expected_fragment):
    rule = f"taxonomy/{rule}"
    path = tmp_path / "src" / "flagmega" / rel_path
    if content is None:
        path.mkdir(parents=True)
        for index in range(21):
            (path / f"m{index:02}.py").write_text("")
    else:
        path.parent.mkdir(parents=True)
        path.write_text(content)

    report = evaluate_lint_gate(tmp_path, rules=(rule,))
    assert report["rules"] == [rule]
    assert report["ok"] is False
    finding_path = (
        "compiler/targets/unknown_vendor"
        if rel_path.startswith("compiler/targets/unknown_vendor/")
        else rel_path
    )
    assert any(
        item["rule"] == rule
        and item["path"] == f"src/flagmega/{finding_path}"
        and item["line"] == 1
        and expected_fragment in item["message"]
        for item in report["findings"]
    )


def test_taxonomy_partial_references_are_scoped_to_the_template_root(tmp_path):
    root = tmp_path / "src/flagmega/compiler/core/codegen"
    triton = root / "triton"
    cpp = root / "cpp/templates"
    triton.mkdir(parents=True)
    cpp.mkdir(parents=True)
    (triton / "_fragment.py.jinja").write_text("body")
    (triton / "wrapper.py.jinja").write_text(
        '{% set fragment = "_fragment.py.jinja" %}{%- include fragment %}'
    )
    (cpp / "_fragment.cpp.jinja").write_text(
        '{% include "_fragment.cpp.jinja" %}'
    )
    (triton / "cross_root.py.jinja").write_text(
        '{% include "../cpp/templates/_fragment.cpp.jinja" %}'
    )
    rule = "taxonomy/file-extension-and-partials"
    report = evaluate_lint_gate(tmp_path, rules=(rule,))
    assert [(item["path"], item["message"]) for item in report["findings"]] == [
        ("src/flagmega/compiler/core/codegen/cpp/templates/_fragment.cpp.jinja", "Template partial is unreferenced"),
    ]


@pytest.mark.parametrize(
    ("rel_path", "source", "expected_fragment"),
    [
        ("src/flagmega/runtime/core/probe.py",
         "from flagmega.runtime.entries.entry_selection import entry_interface\n",
         "forbidden subpackage"),
        ("src/flagmega/runtime/programs/probe.py",
         "from flagmega.runtime.host_staged.loader import is_host_staged_decode_entry\n",
         "feature slice"),
        ("src/flagmega/runtime/programs/probe.py",
         "from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify\n",
         "business schema"),
        ("src/flagmega/runtime/programs/probe.py",
         "def f(rt):\n    return getattr(rt, '_expert_bank', None)\n",
         "expert_bank"),
        ("src/flagmega/runtime/hal/nvidia/probe.py",
         'OP = "nn.gated_delta_net"\n',
         "nn.gated_delta_net"),
        ("src/flagmega/runtime/hal/hexagon/pipeline_extra.py",
         "VALUE = 1\n",
         "does not belong under runtime/hal/"),
        ("src/flagmega/runtime/core/module.py",
         "VALUE = 1\n",
         "Retired compatibility forwarding barrel"),
        ("tests/runtime/test_flat_regression.py",
         "def test_x():\n    pass\n",
         "not flat tests/runtime/"),
        ("src/flagmega/serving/lifecycle/probe.py",
         "from flagmega.serving.providers.hexagon import HexagonGgmlServerSession\n",
         "feature slice"),
        ("src/flagmega/serving/engine/probe.py",
         "from flagmega.serving.transport.server import OllamaServer\n",
         "forbidden subpackage"),
        ("src/flagmega/serving/backends/probe.py",
         'METHOD = "dflash2"\n',
         "dflash2"),
        ("src/flagmega/serving/hexagon_ggml.py",
         "VALUE = 1\n",
         "Retired compatibility forwarding barrel"),
        ("tests/serving/test_flat_regression.py",
         "def test_x():\n    pass\n",
         "not flat tests/serving/"),
        ("src/flagmega/lint/core/probe.py",
         "from flagmega.lint.rules.arch.layers import LAYER_DAG\n",
         "forbidden subpackage"),
        ("src/flagmega/lint/rules/arch/probe.py",
         "from flagmega.lint.rules.taxonomy.naming import PLATFORM_VOCAB\n",
         "feature slice"),
        ("src/flagmega/lint/cli/probe.py",
         "from flagmega.lint.rules.budgets.limits import FILE_SIZE\n",
         "forbidden subpackage"),
        ("src/flagmega/lint/architecture.py",
         "VALUE = 1\n",
         "Retired compatibility forwarding barrel"),
        ("tests/lint/test_flat_regression.py",
         "def test_x():\n    pass\n",
         "not flat tests/lint/"),
        ("src/flagmega/optimize/core/probe.py",
         "from flagmega.optimize.state.machine import load_state\n",
         "forbidden subpackage"),
        ("src/flagmega/optimize/publishing/probe.py",
         "from flagmega.optimize.workflow.brief import next_action\n",
         "feature slice"),
        ("src/flagmega/optimize/core/lease.py",
         'CMD = "nvidia-smi"\n',
         "nvidia-smi"),
        ("src/flagmega/optimize/resources.py",
         "VALUE = 1\n",
         "Retired compatibility forwarding barrel"),
        ("tests/optimize/test_flat_regression.py",
         "def test_x():\n    pass\n",
         "not flat tests/optimize/"),
        ("src/flagmega/analyze/core/probe.py",
         "from flagmega.analyze.cubin.collector import collect_cubin_facts\n",
         "feature slice"),
        ("src/flagmega/analyze/artifact/probe.py",
         "from flagmega.analyze.ttgir.parser import supports_ttgir\n",
         "feature slice"),
        ("src/flagmega/analyze/core/probe.py",
         'METRIC = "pdl_wait_count"\n',
         "pdl_wait"),
        ("src/flagmega/analyze/facts.py",
         "VALUE = 1\n",
         "Retired compatibility forwarding barrel"),
        ("tests/analyze/test_flat_regression.py",
         "def test_x():\n    pass\n",
         "not flat tests/analyze/"),
        ("src/flagmega/artifacts/core/probe.py",
         "from flagmega.artifacts.serve.manifest import SERVE_ARTIFACT_SCHEMA\n",
         "feature slice"),
        ("src/flagmega/artifacts/readonly/probe.py",
         "from flagmega.artifacts.package.writer import write_artifact\n",
         "forbidden subpackage"),
        ("src/flagmega/artifacts/core/probe.py",
         'ASSET = "dflash2"\n',
         "dflash2"),
        ("src/flagmega/artifacts/manifest.py",
         "VALUE = 1\n",
         "Retired compatibility forwarding barrel"),
        ("tests/artifacts/test_flat_regression.py",
         "def test_x():\n    pass\n",
         "not flat tests/artifacts/"),
        ("src/flagmega/compiler/core/passes/probe.py",
         "from flagmega.compiler.models.llama3 import Llama3ModelImporter\n",
         "feature slice"),
        ("src/flagmega/compiler/ops/norm/probe.py",
         "from flagmega.compiler.targets.nvidia import sm90\n",
         "feature slice"),
        ("src/flagmega/compiler/models/llama3/probe.py",
         "from flagmega.compiler.ops.norm import evaluate\n",
         "feature slice"),
        ("src/flagmega/compiler/core/passes/distributed/policy.py",
         'OPS = ("nn.rms_norm",)\n',
         "nn.rms_norm"),
        ("src/flagmega/compiler/core/importer/core/model.py",
         'ARCH = "LlamaForCausalLM"\n',
         "LlamaForCausalLM"),
        ("src/flagmega/compiler/rules/__init__.py",
         "VALUE = 1\n",
         "Retired compatibility forwarding barrel"),
    ],
)
def test_module_slice_boundaries_reject_regressions(tmp_path, rel_path, source, expected_fragment):
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    (tmp_path / "src/flagmega/runtime").mkdir(parents=True, exist_ok=True)

    report = evaluate_lint_gate(tmp_path, rules=("arch/module-slice-boundaries",))
    assert report["ok"] is False
    assert any(expected_fragment in item["message"] for item in report["findings"]), report["findings"]
