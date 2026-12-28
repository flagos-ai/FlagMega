# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for architecture purity, boundary, and schedule-config lint rules."""

import pytest

from flagmega.lint import evaluate_lint_gate

SOURCE = "src/flagmega/"
FTT_ARCH = "compiler/codegen/cpp/ftt/include/ftt/arch/"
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
    ("arch/no-cross-backend-templates", "compiler/codegen/triton/kernels/probe.cu.jinja", "",
     "compiler/codegen/cpp/templates/probe.cpp.jinja", ""),
    ("arch/no-cross-backend-templates", "compiler/codegen/triton/foreign.hpp", "",
     "compiler/codegen/triton/kernels/probe.py.jinja", ""),
    ("arch/no-cross-backend-templates", "compiler/codegen/cpp/templates/probe.py.jinja", "",
     "compiler/codegen/cpp/probe.py", "from . import triton"),
    ("arch/no-cross-backend-templates", "compiler/codegen/cpp/probe.py", "from triton.language import jit",
     "compiler/codegen/triton/probe.py", "import triton"),
    ("arch/no-hardcoded-model-magic", "runtime/core/work.py", "_QSA_WEIGHTS_BASE = 2680345856",
     "runtime/core/allocate.py", "CAPACITY = 48 * (1 << 20)\nBOUND = 1 << 24\nDEFAULT = 48 * 1024**2"),
    ("arch/no-hardcoded-model-magic", "abi/work.py", "BASE = 2680345856",
     "abi/load.py", "def allocate(offset):\n    return offset"),
    ("arch/no-hardcoded-model-magic", "compiler/passes/work.py", "EXPECTED_KERNEL_COUNT: int = 27",
     "compiler/passes/count.py", "count = len(kernels)"),
    ("arch/no-hardcoded-model-magic", "compiler/codegen/work.py", "_LINEAR_LAYERS = [1, 5, 9]",
     "compiler/codegen/shape.py", "def shape():\n    return 2680345856"),
    ("arch/no-opaque-adapters-or-run-artifacts", "runtime/score49.py", "",
     "compiler/targets/vendor/score49.py", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/codegen/triton/kernels/r006_foo.py.jinja", "",
     "compiler/codegen/triton/kernels/foo.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/codegen/runs/_r047_probe.py", "",
     "compiler/codegen/triton/kernels/probe_v1.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "abi/probe_r047_copy.py", "",
     "compiler/codegen/cpp/templates/stable_t3.cpp.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/codegen/triton/kernels/probe_t3.py.jinja", "",
     "compiler/codegen/triton/kernels/probe3.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/codegen/triton/kernels/probe_v2.py.jinja", "",
     "compiler/codegen/triton/kernels/probe_v1.py.jinja", ""),
    ("arch/no-post-codegen-fusion", "compiler/codegen/cpp/probe.py", "apply_hexagon_fusions(render_calls)",
     "compiler/codegen/cpp/render.py", "for call in render_calls: emit(call)"),
    ("arch/no-post-codegen-fusion", "compiler/codegen/cpp/probe.py",
     'import re\nre.search(r"_call_\\d+", symbol)',
     "compiler/codegen/cpp/render.py", 'symbol = f"model_call_{i}_kernel"'),
    ("arch/no-post-codegen-fusion", "compiler/codegen/cpp/probe.py",
     'marker = f"_call_{ordinal}_"\nowner = symbol.split(marker)[0]',
     "compiler/codegen/cpp/render.py", 'marker = f"_call_{ordinal}_"\nrender(symbol, marker)'),
    ("arch/no-post-codegen-fusion", "compiler/codegen/cpp/probe.py",
     'descriptor["render_calls"][:] = collapse_calls(calls)',
     "compiler/codegen/cpp/render.py", 'descriptor = {"render_calls": calls}'),
    ("arch/no-post-codegen-fusion", "compiler/codegen/cpp/platforms/spacemit/k3/fusions.py",
     "def fuse_calls(events, calls): pass",
     "compiler/passes/fusions.py", "def fuse_calls(events, calls): pass"),
    ("arch/no-tir-fusion", "compiler/targets/nvidia/sm120/target.py",
     "class T:\n    def rewrite_lowered_tir(self, m): return m\n",
     "compiler/targets/nvidia/sm120/target.py",
     "class T:\n    def form_fused_regions(self, m): return m\n"),
    ("arch/no-tir-fusion", "compiler/passes/tir/lowering/fuse_pointwise.py",
     "def run(m): return m\n",
     "compiler/rules/neutral/fusion/fuse_pointwise.py",
     "def run(m): return m\n"),
    ("arch/no-tir-fusion", "compiler/passes/tir/lowering/lower_q8.py",
     "def fuse_rms_norm_q8_nodes(nodes): return nodes\n",
     "compiler/rules/neutral/fusion/fuse_quantized_activations.py",
     "def fuse_quantized_activations(m): return m\n"),
    ("arch/no-tir-fusion", "compiler/codegen/triton/programs/verify_projections.py",
     "def fuse_projections(nodes): return nodes\n",
     "compiler/codegen/triton/families/fused_blocks.py",
     "class FusedRegionCandidateProvider: pass\n"),
    ("arch/no-tir-fusion", "compiler/passes/tir/lowering/rewrite_q8.py",
     "from dataclasses import replace\ndef lower(m):\n    return [replace(n, attrs={'candidate': 'tir.q8'}) if n.op == 'tir.kernel' else n for n in m.nodes]\n",
     "compiler/passes/tir/lowering/align.py",
     "def align(m): return m\n"),
    ("arch/ftt-arch-boundary", FTT_ARCH + "hexagon/moe_hvx.h", "",
     FTT_ARCH + "hexagon/primitive_ops_hvx.h", ""),
    ("arch/ftt-arch-boundary", FTT_ARCH + "hexagon/detail/attention.hpp", "",
     FTT_ARCH + "hexagon/host_api.h", ""),
    (PURITY, "abi/memory/probe.py", 'variant = "sm120"\nfrom foo import qwen',
     "abi/memory/layout.py", 'variant = "linear"\n# qwen and sm120'),
    (PURITY, "io/wire_names.py", 'tag = "sm120_qwen4"\n',
     "io/wire_format.py", 'def load_tensor(key, *, device="cpu"): pass'),
    (PURITY, "compiler/passes/probe.py", 'def choose():\n    return "Qwen4"\n',
     "compiler/targets/vendor/probe.py", 'variant = "Qwen4"'),
    (PURITY, "ir/g32_decode.py", "", "ir/layout.py", 'name = "common"'),
    (PURITY, "compiler/stages.py", "from hardware.esp32 import config", "contracts/layout.py", "mode = 'generic'"),
    (TEMPLATE_PURITY, "compiler/codegen/triton/kernels/embedding/embedding/decode.py.jinja",
     '{% if platform == "ascend" %}x{% endif %}\n',
     "compiler/codegen/triton/kernels/embedding/embedding/platforms/ascend/decode.py.jinja",
     '{% if platform == "ascend" %}x{% endif %}\n'),
    (TEMPLATE_PURITY, "compiler/codegen/triton/families/templates/elementwise.py.jinja",
     "tl.inline_asm_elementwise('ptx')\n",
     "compiler/codegen/triton/families/templates/platforms/nvidia/elementwise.py.jinja",
     "tl.inline_asm_elementwise('ptx')\n"),
    (TEMPLATE_PURITY, "compiler/codegen/cpp/templates/entrypoints/call_graph.cpp.jinja",
     "cudaError_t err = cudaSuccess;\n",
     "compiler/codegen/cpp/templates/entrypoints/platforms/nvidia/launch.cpp.jinja",
     "cudaError_t err = cudaSuccess;\n"),
    (TEMPLATE_PURITY, "compiler/codegen/cpp/templates/shared/norm/norm_kernels.cpp.jinja",
     '{% include "kernels/norm/platforms/hexagon/local.cpp.jinja" %}\n',
     "compiler/codegen/cpp/templates/kernels/norm/platforms/hexagon/local.cpp.jinja",
     "#include <ftt/arch/hexagon/ukernels_norm.h>\n"),
    (SCHEDULE_PURITY, "compiler/codegen/triton/cost_model.py",
     'def score(target):\n    return 16 if getattr(target, "codegen_platform", None) == "amd" else 24\n',
     "compiler/codegen/triton/cost_model.py",
     "def score(target):\n    return target.hardware.compute.max_blocks_per_unit\n"),
    (SCHEDULE_PURITY, "compiler/codegen/triton/families/new_family.py",
     'def choose(target):\n    return 1 if getattr(target, "codegen_architecture", None) == "sm120" else 2\n',
     "compiler/codegen/triton/families/new_family.py",
     "def choose(target):\n    return target.hardware.compute.count\n"),
    (SCHEDULE_PURITY, "compiler/codegen/triton/implementation.py",
     "class TritonImplementationModel:\n    preferences: dict = {}\n",
     "compiler/codegen/triton/implementation.py",
     "class TritonImplementationModel:\n    implementations: tuple = ()\n"),
    (SCHEDULE_PURITY, "contracts/schedule_heuristics.py",
     'def pick(vendor):\n    return 64 if vendor == "nvidia" else 32\n',
     "contracts/schedule_heuristics.py",
     "def pick(compute):\n    return compute.warp_or_lane_width\n"),
    (SCHEDULE_PURITY, "compiler/passes/graph/tensor/fuse_regions.py",
     'def allow(target):\n    return target != "amd"\n',
     "compiler/passes/graph/tensor/fuse_regions.py",
     "def allow(profile):\n    return 'norm_rope' in profile.enabled_patterns\n"),
])
def test_architecture_rules(tmp_path, rule, path, source, allowed_path, allowed_source):
    write(tmp_path, SOURCE + allowed_path, allowed_source)
    assert findings(tmp_path, rule) == []
    write(tmp_path, SOURCE + path, source)
    result = findings(tmp_path, rule)
    assert result and {item["path"] for item in result} == {SOURCE + path}


def test_runtime_hal_allowance_is_limited_to_thin_glue(tmp_path):
    path = SOURCE + "runtime/hal/vendor/driver.c"
    rule = "arch/no-runtime-kernels"
    write(tmp_path, path, "\n" * 200)
    assert findings(tmp_path, rule) == []
    write(tmp_path, path, "\n" * 201)
    assert findings(tmp_path, rule)[0]["path"] == path


def test_purity_tracks_platform_taxonomy(tmp_path, monkeypatch):
    from flagmega.lint.core import vocab

    monkeypatch.setitem(vocab.ALLOWED_VENDORS, "sample_vendor", frozenset({"newchip42", "common"}))
    write(tmp_path, SOURCE + "abi/probe.py", 'flavor = "sample_vendor"\narch = "newchip42"\n')
    assert len(findings(tmp_path, PURITY)) == 2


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
    write(tmp_path, SOURCE + "compiler/targets/demo/chip.toml", valid)
    assert findings(tmp_path, SCHEDULE_PURITY) == []

    bad = valid.replace("num_warps = 4", "num_warps = 8")
    write(tmp_path, SOURCE + "compiler/targets/demo/chip.toml", bad)
    result = findings(tmp_path, SCHEDULE_PURITY)
    assert len(result) == 1 and "warp cap" in result[0]["message"]

    bad_fusion = (
        valid
        + '\n[[fusion_rules]]\npattern = "norm_quant"\naction = "prefer"\nweight_encoding = "nvfp4"\n'
    )
    write(tmp_path, SOURCE + "compiler/targets/demo/chip.toml", bad_fusion)
    result = findings(tmp_path, SCHEDULE_PURITY)
    assert len(result) == 1 and "Unsupported quantization encoding" in result[0]["message"]


def test_schedule_config_purity_rejects_hardcoded_tile_in_bindings(tmp_path):
    write(
        tmp_path,
        SOURCE + "compiler/codegen/triton/families/bindings/attention/demo.py",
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
        SOURCE + "compiler/codegen/triton/families/bindings/attention/demo.py",
        "def attn_call(raw):\n"
        "    params = raw.get('parameters', {})\n"
        "    block_size = int(params.get('tile_kv', 32))\n"
        "    return {'tile_kv': block_size, 'k_tile': min(int(params.get('tile_k', 128)), raw['k'])}\n",
    )
    assert findings(tmp_path, SCHEDULE_PURITY) == []
