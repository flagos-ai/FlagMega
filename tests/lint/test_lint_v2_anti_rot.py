# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import subprocess

import pytest

from flagmega.lint import evaluate_lint_gate

SOURCE = "src/flagmega/"
FTT_ARCH = "codegen/cpp/ftt/include/ftt/arch/"
LEDGER = '[meta]\nschema = "flagmega.debt-ledger/v1"\n'
SIZE = "budget/file-and-dir-size"
SURFACE = "budget/core-surface-cap"
RATCHET = "ratchet/debt-ledger-monotonic"
PURITY = "arch/abi-and-core-purity"
TEMPLATE_PURITY = "arch/portable-template-purity"
SCHEDULE_PURITY = "arch/schedule-config-purity"


def write(root, path, source):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(source, encoding="utf-8")
    return file


def findings(root, *rules, **options):
    report = evaluate_lint_gate(root, rules=rules, **options)
    assert report["rules"] == list(rules)
    return report["findings"]


@pytest.mark.parametrize(("rule", "path", "source", "allowed_path", "allowed_source"), [
    ("arch/no-runtime-kernels", "runtime/core/work.py", "@triton.jit\ndef kernel(): pass",
     "runtime/core/launch.py", "def launch(kernel): kernel()"),
    ("arch/no-runtime-kernels", "runtime/core/work.py", "from triton import jit as compile_kernel\n"
     "@compile_kernel()\ndef kernel(): pass", "runtime/hal/vendor/driver.c", "/* Driver glue */"),
    ("arch/no-runtime-kernels", "runtime/hal/driver.py", "@tl.jit\ndef work(): pass",
     "runtime/native/helper.c", ""),
    ("arch/no-runtime-kernels", "runtime/core/work.cu", "", "runtime/hal/hexagon/common/helper.c", ""),
    ("arch/no-runtime-kernels", "runtime/backends/demo_adapters/activation.py", "pass",
     "runtime/backends/demo/activation.py", "pass"),
    ("arch/no-runtime-kernels", "runtime/backends/kernels/activation.py", "pass",
     "runtime/backends/kernels/__init__.py", ""),
    ("arch/no-cross-backend-templates", "codegen/triton/kernels/probe.cu.jinja", "",
     "codegen/cpp/templates/probe.cpp.jinja", ""),
    ("arch/no-cross-backend-templates", "codegen/triton/foreign.hpp", "",
     "codegen/triton/kernels/probe.py.jinja", ""),
    ("arch/no-cross-backend-templates", "codegen/cpp/templates/probe.py.jinja", "",
     "codegen/cpp/probe.py", "from . import triton"),
    ("arch/no-cross-backend-templates", "codegen/cpp/probe.py", "from triton.language import jit",
     "codegen/triton/probe.py", "import triton"),
    ("arch/no-hardcoded-model-magic", "runtime/core/work.py", "_QSA_WEIGHTS_BASE = 2680345856",
     "runtime/core/allocate.py", "CAPACITY = 48 * (1 << 20)\nBOUND = 1 << 24\nDEFAULT = 48 * 1024**2"),
    ("arch/no-hardcoded-model-magic", "abi/work.py", "BASE = 2680345856",
     "abi/load.py", "def allocate(offset):\n    return offset"),
    ("arch/no-hardcoded-model-magic", "passes/work.py", "EXPECTED_KERNEL_COUNT: int = 27",
     "passes/count.py", "count = len(kernels)"),
    ("arch/no-hardcoded-model-magic", "codegen/work.py", "_LINEAR_LAYERS = [1, 5, 9]",
     "codegen/shape.py", "def shape():\n    return 2680345856"),
    ("arch/no-opaque-adapters-or-run-artifacts", "runtime/score49.py", "",
     "targets/vendor/score49.py", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "codegen/triton/kernels/r006_foo.py.jinja", "",
     "codegen/triton/kernels/foo.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "codegen/runs/_r047_probe.py", "",
     "codegen/triton/kernels/probe_v1.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "abi/probe_r047_copy.py", "",
     "codegen/cpp/templates/stable_t3.cpp.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "codegen/triton/kernels/probe_t3.py.jinja", "",
     "codegen/triton/kernels/probe3.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "codegen/triton/kernels/probe_v2.py.jinja", "",
     "codegen/triton/kernels/probe_v1.py.jinja", ""),
    ("arch/no-post-codegen-fusion", "codegen/cpp/probe.py", "apply_hexagon_fusions(render_calls)",
     "codegen/cpp/render.py", "for call in render_calls: emit(call)"),
    ("arch/no-post-codegen-fusion", "codegen/cpp/probe.py",
     'import re\nre.search(r"_call_\\d+", symbol)',
     "codegen/cpp/render.py", 'symbol = f"model_call_{i}_kernel"'),
    ("arch/no-post-codegen-fusion", "codegen/cpp/probe.py",
     'marker = f"_call_{ordinal}_"\nowner = symbol.split(marker)[0]',
     "codegen/cpp/render.py", 'marker = f"_call_{ordinal}_"\nrender(symbol, marker)'),
    ("arch/no-post-codegen-fusion", "codegen/cpp/probe.py",
     'descriptor["render_calls"][:] = collapse_calls(calls)',
     "codegen/cpp/render.py", 'descriptor = {"render_calls": calls}'),
    ("arch/no-post-codegen-fusion", "codegen/cpp/platforms/spacemit/k3/fusions.py",
     "def fuse_calls(events, calls): pass",
     "passes/fusions.py", "def fuse_calls(events, calls): pass"),
    ("arch/no-tir-fusion", "targets/nvidia/sm120/target.py",
     "class T:\n    def rewrite_lowered_tir(self, m): return m\n",
     "targets/nvidia/sm120/target.py",
     "class T:\n    def form_fused_regions(self, m): return m\n"),
    ("arch/no-tir-fusion", "passes/tir/lowering/fuse_pointwise.py",
     "def run(m): return m\n",
     "rules/neutral/fusion/fuse_pointwise.py",
     "def run(m): return m\n"),
    ("arch/no-tir-fusion", "passes/tir/lowering/lower_q8.py",
     "def fuse_rms_norm_q8_nodes(nodes): return nodes\n",
     "rules/neutral/fusion/fuse_quantized_activations.py",
     "def fuse_quantized_activations(m): return m\n"),
    ("arch/no-tir-fusion", "codegen/triton/programs/verify_projections.py",
     "def fuse_projections(nodes): return nodes\n",
     "codegen/triton/families/fused_blocks.py",
     "class FusedRegionCandidateProvider: pass\n"),
    ("arch/no-tir-fusion", "passes/tir/lowering/rewrite_q8.py",
     "from dataclasses import replace\ndef lower(m):\n    return [replace(n, attrs={'candidate': 'tir.q8'}) if n.op == 'tir.kernel' else n for n in m.nodes]\n",
     "passes/tir/lowering/align.py",
     "def align(m): return m\n"),
    ("arch/ftt-arch-boundary", FTT_ARCH + "hexagon/moe_hvx.h", "",
     FTT_ARCH + "hexagon/primitive_ops_hvx.h", ""),
    ("arch/ftt-arch-boundary", FTT_ARCH + "hexagon/detail/attention.hpp", "",
     FTT_ARCH + "hexagon/host_api.h", ""),
    (PURITY, "abi/memory/probe.py", 'variant = "sm120"\nfrom foo import qwen',
     "abi/memory/layout.py", 'variant = "linear"\n# qwen and sm120'),
    (PURITY, "io/wire_names.py", 'tag = "sm120_qwen4"\n',
     "io/wire_format.py", 'def load_tensor(key, *, device="cpu"): pass'),
    (PURITY, "passes/probe.py", 'def choose():\n    return "Qwen4"\n',
     "targets/vendor/probe.py", 'variant = "Qwen4"'),
    (PURITY, "ir/g32_decode.py", "", "ir/layout.py", 'name = "common"'),
    (PURITY, "stages.py", "from hardware.esp32 import config", "contracts/layout.py", "mode = 'generic'"),
    (TEMPLATE_PURITY, "codegen/triton/kernels/embedding/embedding/decode.py.jinja",
     '{% if platform == "ascend" %}x{% endif %}\n',
     "codegen/triton/kernels/embedding/embedding/platforms/ascend/decode.py.jinja",
     '{% if platform == "ascend" %}x{% endif %}\n'),
    (TEMPLATE_PURITY, "codegen/triton/families/templates/elementwise.py.jinja",
     "tl.inline_asm_elementwise('ptx')\n",
     "codegen/triton/families/templates/platforms/nvidia/elementwise.py.jinja",
     "tl.inline_asm_elementwise('ptx')\n"),
    (TEMPLATE_PURITY, "codegen/cpp/templates/entrypoints/call_graph.cpp.jinja",
     "cudaError_t err = cudaSuccess;\n",
     "codegen/cpp/templates/entrypoints/platforms/nvidia/launch.cpp.jinja",
     "cudaError_t err = cudaSuccess;\n"),
    (TEMPLATE_PURITY, "codegen/cpp/templates/shared/norm/norm_kernels.cpp.jinja",
     '{% include "kernels/norm/platforms/hexagon/local.cpp.jinja" %}\n',
     "codegen/cpp/templates/kernels/norm/platforms/hexagon/local.cpp.jinja",
     "#include <ftt/arch/hexagon/ukernels_norm.h>\n"),
    (SCHEDULE_PURITY, "codegen/triton/cost_model.py",
     'def score(target):\n    return 16 if getattr(target, "codegen_platform", None) == "amd" else 24\n',
     "codegen/triton/cost_model.py",
     "def score(target):\n    return target.hardware.compute.max_blocks_per_unit\n"),
    (SCHEDULE_PURITY, "codegen/triton/families/new_family.py",
     'def choose(target):\n    return 1 if getattr(target, "codegen_architecture", None) == "sm120" else 2\n',
     "codegen/triton/families/new_family.py",
     "def choose(target):\n    return target.hardware.compute.count\n"),
    (SCHEDULE_PURITY, "codegen/triton/implementation.py",
     "class TritonImplementationModel:\n    preferences: dict = {}\n",
     "codegen/triton/implementation.py",
     "class TritonImplementationModel:\n    implementations: tuple = ()\n"),
    (SCHEDULE_PURITY, "contracts/schedule_heuristics.py",
     'def pick(vendor):\n    return 64 if vendor == "nvidia" else 32\n',
     "contracts/schedule_heuristics.py",
     "def pick(compute):\n    return compute.warp_or_lane_width\n"),
    (SCHEDULE_PURITY, "passes/graph/tensor/fuse_regions.py",
     'def allow(target):\n    return target != "amd"\n',
     "passes/graph/tensor/fuse_regions.py",
     "def allow(profile):\n    return 'norm_rope' in profile.enabled_patterns\n"),
])
def test_architecture_rules(tmp_path, rule, path, source, allowed_path, allowed_source):
    write(tmp_path, SOURCE + allowed_path, allowed_source)
    assert findings(tmp_path, rule) == []
    write(tmp_path, SOURCE + path, source)
    result = findings(tmp_path, rule)
    assert result and {item["path"] for item in result} == {SOURCE + path}


@pytest.mark.parametrize(("path", "limit"), [
    ("ir/large.py", 500), ("codegen/cpp/large.h", 600), ("codegen/cpp/large.hpp", 600),
    ("codegen/triton/large.py.jinja", 250),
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
    vendor = SOURCE + FTT_ARCH + "hexagon"
    for i in range(10):
        write(tmp_path, f"{vendor}/detail/header_{i}.h", "\n" * 500)
    assert findings(tmp_path, SIZE) == []
    write(tmp_path, f"{vendor}/arch_types.h", "\n")
    result = findings(tmp_path, SIZE)
    assert len(result) == 1
    assert result[0]["path"] == vendor
    assert "5001 LOC" in result[0]["message"]


def test_runtime_hal_allowance_is_limited_to_thin_glue(tmp_path):
    path = SOURCE + "runtime/hal/vendor/driver.c"
    rule = "arch/no-runtime-kernels"
    write(tmp_path, path, "\n" * 200)
    assert findings(tmp_path, rule) == []
    write(tmp_path, path, "\n" * 201)
    assert findings(tmp_path, rule)[0]["path"] == path


def test_purity_tracks_platform_taxonomy(tmp_path, monkeypatch):
    from flagmega.lint import taxonomy

    monkeypatch.setitem(taxonomy._ALLOWED_VENDORS, "sample_vendor", frozenset({"newchip42", "common"}))
    write(tmp_path, SOURCE + "abi/probe.py", 'flavor = "sample_vendor"\narch = "newchip42"\n')
    assert len(findings(tmp_path, PURITY)) == 2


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
    ("max_nn_op_definitions", "dialects/probe.py", '@op_definition(name="custom.op", namespace="nn")\n'
     'class Op: pass\n', 22),
    ("max_stages", "stages.py", 'register_stage(Stage("probe"))\n', 14),
    ("max_target_methods", "contracts/target.py", "    def method{index}(self): ...\n", 10),
    ("max_jinja_templates", "codegen/{index}.jinja", "", 110),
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
    rule = "arch/ftt-arch-boundary"
    path = SOURCE + FTT_ARCH + "hexagon/moe_hvx.h"
    ledger = LEDGER + f'\n[exemptions."{rule}"]\nfiles = ["{path}"]\n'
    file = write(tmp_path, path, "")
    write(tmp_path, "ci/debt-ledger.toml", ledger)
    assert findings(tmp_path, rule, RATCHET) == []
    file.unlink()
    assert "stale debt-ledger entry" in findings(tmp_path, RATCHET)[0]["message"]
    file = write(tmp_path, SOURCE + FTT_ARCH + "hexagon/primitive_ops.h", "")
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
    write(tmp_path, SOURCE + "stages.py", "register_stage(Stage('added'))")
    write(tmp_path, "ci/debt-ledger.toml", LEDGER + "[budgets]\nmax_stages = 1\n" + ledger
          + f'502\n"{second}" = 501\n')
    assert findings(tmp_path, SIZE, SURFACE) == []
    result = findings(tmp_path, RATCHET, changed_only=True)
    assert len(result) == 3


def test_changed_only_reports_directory_and_global_budget_findings(tmp_path):
    git(tmp_path, "init")
    vendor = SOURCE + FTT_ARCH + "hexagon"
    for i in range(10):
        write(tmp_path, f"{vendor}/header_{i}.h", "\n" * 500)
    write(tmp_path, f"{vendor}/arch_types.h", "\n")
    write(tmp_path, SOURCE + "ir/probe.py", '@op_definition("nn.probe")\nclass Op: pass\n' * 23)
    result = findings(tmp_path, SIZE, SURFACE, changed_only=True)
    assert [item["rule"] for item in result] == [SURFACE, SIZE]


def test_schedule_config_purity_rejects_infeasible_toml_rule(tmp_path):
    valid = (
        'target_name = "demo-chip"\nvendor = "demo"\narch = "chip"\n'
        'execution_model = "simt"\ndefault_backend = "triton"\nsupported_backends = ["triton"]\n'
        'reference_device = "Demo"\nsources = ["spec"]\nquant_encodings = ["q4_0"]\n\n'
        '[compute]\nname = "sm"\ncount = 8\nwarp_or_lane_width = 32\nmax_threads_per_block = 256\n'
        'max_blocks_per_unit = 16\nmax_warps_per_block = 4\n\n'
        '[[memory]]\nname = "hbm"\ncapacity_bytes = 1073741824\nbandwidth_gbps = 512\nalignment_bytes = 128\n\n'
        '[[schedule_rules]]\nop_kind = "matmul"\ntile_m = 1\ntile_n = 16\ntile_k = 32\nnum_warps = 4\n'
        'rationale = "Valid demo rule"\n'
    )
    write(tmp_path, SOURCE + "targets/demo/chip.toml", valid)
    assert findings(tmp_path, SCHEDULE_PURITY) == []

    bad = valid.replace("num_warps = 4", "num_warps = 8")
    write(tmp_path, SOURCE + "targets/demo/chip.toml", bad)
    result = findings(tmp_path, SCHEDULE_PURITY)
    assert len(result) == 1 and "warp cap" in result[0]["message"]

    bad_fusion = (
        valid
        + '\n[[fusion_rules]]\npattern = "norm_quant"\naction = "prefer"\nweight_encoding = "nvfp4"\n'
    )
    write(tmp_path, SOURCE + "targets/demo/chip.toml", bad_fusion)
    result = findings(tmp_path, SCHEDULE_PURITY)
    assert len(result) == 1 and "Unsupported quantization encoding" in result[0]["message"]


def test_schedule_config_purity_rejects_hardcoded_tile_in_bindings(tmp_path):
    write(
        tmp_path,
        SOURCE + "codegen/triton/families/bindings/attention/demo.py",
        "def attn_call(raw):\n"
        "    params = raw.get('parameters', {})\n"
        "    block_size = 16 if raw['width'] > 128 else 32\n"
        "    return {'tile_kv': block_size, 'k_tile': min(64, raw['k'])}\n",
    )
    result = findings(tmp_path, SCHEDULE_PURITY)
    assert len(result) == 2
    assert any("shape-threshold" in item["message"] for item in result)
    assert any("tile clamp" in item["message"] for item in result)

    write(
        tmp_path,
        SOURCE + "codegen/triton/families/bindings/attention/demo.py",
        "def attn_call(raw):\n"
        "    params = raw.get('parameters', {})\n"
        "    block_size = int(params.get('tile_kv', 32))\n"
        "    return {'tile_kv': block_size, 'k_tile': min(int(params.get('tile_k', 128)), raw['k'])}\n",
    )
    assert findings(tmp_path, SCHEDULE_PURITY) == []
