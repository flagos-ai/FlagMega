# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for architecture purity, boundary, and schedule-config lint rules."""

import pytest

from flagmega.lint import evaluate_lint_gate

SOURCE = "src/flagmega/"
FTT_ROOT = "src/ftt/"
FTT_ARCH = FTT_ROOT + "include/ftt/arch/"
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
    ("arch/no-cross-backend-templates", "compiler/core/codegen/triton/kernels/probe.cu.jinja", "",
     "compiler/core/codegen/cpp/templates/probe.cpp.jinja", ""),
    ("arch/no-cross-backend-templates", "compiler/core/codegen/triton/foreign.hpp", "",
     "compiler/core/codegen/triton/kernels/probe.py.jinja", ""),
    ("arch/no-cross-backend-templates", "compiler/core/codegen/cpp/templates/probe.py.jinja", "",
     "compiler/core/codegen/cpp/probe.py", "from . import triton"),
    ("arch/no-cross-backend-templates", "compiler/core/codegen/cpp/probe.py", "from triton.language import jit",
     "compiler/core/codegen/triton/probe.py", "import triton"),
    ("arch/no-hardcoded-model-magic", "runtime/core/work.py", "_QSA_WEIGHTS_BASE = 2680345856",
     "runtime/core/allocate.py", "CAPACITY = 48 * (1 << 20)\nBOUND = 1 << 24\nDEFAULT = 48 * 1024**2"),
    ("arch/no-hardcoded-model-magic", "abi/work.py", "BASE = 2680345856",
     "abi/load.py", "def allocate(offset):\n    return offset"),
    ("arch/no-hardcoded-model-magic", "compiler/core/passes/work.py", "EXPECTED_KERNEL_COUNT: int = 27",
     "compiler/core/passes/count.py", "count = len(kernels)"),
    ("arch/no-hardcoded-model-magic", "compiler/core/codegen/work.py", "_LINEAR_LAYERS = [1, 5, 9]",
     "compiler/core/codegen/shape.py", "def shape():\n    return 2680345856"),
    ("arch/no-opaque-adapters-or-run-artifacts", "runtime/score49.py", "",
     "compiler/targets/vendor/score49.py", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/core/codegen/triton/kernels/r006_foo.py.jinja", "",
     "compiler/core/codegen/triton/kernels/foo.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/core/codegen/runs/_r047_probe.py", "",
     "compiler/core/codegen/triton/kernels/probe_v1.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "abi/probe_r047_copy.py", "",
     "compiler/core/codegen/cpp/templates/stable_t3.cpp.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/core/codegen/triton/kernels/probe_t3.py.jinja", "",
     "compiler/core/codegen/triton/kernels/probe3.py.jinja", ""),
    ("arch/no-opaque-adapters-or-run-artifacts", "compiler/core/codegen/triton/kernels/probe_v2.py.jinja", "",
     "compiler/core/codegen/triton/kernels/probe_v1.py.jinja", ""),
    ("arch/no-post-codegen-fusion", "compiler/core/codegen/cpp/probe.py", "apply_hexagon_fusions(render_calls)",
     "compiler/core/codegen/cpp/render.py", "for call in render_calls: emit(call)"),
    ("arch/no-post-codegen-fusion", "compiler/core/codegen/cpp/probe.py",
     'import re\nre.search(r"_call_\\d+", symbol)',
     "compiler/core/codegen/cpp/render.py", 'symbol = f"model_call_{i}_kernel"'),
    ("arch/no-post-codegen-fusion", "compiler/core/codegen/cpp/probe.py",
     'marker = f"_call_{ordinal}_"\nowner = symbol.split(marker)[0]',
     "compiler/core/codegen/cpp/render.py", 'marker = f"_call_{ordinal}_"\nrender(symbol, marker)'),
    ("arch/no-post-codegen-fusion", "compiler/core/codegen/cpp/probe.py",
     'descriptor["render_calls"][:] = collapse_calls(calls)',
     "compiler/core/codegen/cpp/render.py", 'descriptor = {"render_calls": calls}'),
    ("arch/no-post-codegen-fusion", "compiler/core/codegen/cpp/platforms/spacemit/k3/fusions.py",
     "def fuse_calls(events, calls): pass",
     "compiler/core/passes/fusions.py", "def fuse_calls(events, calls): pass"),
    ("arch/no-tir-fusion", "compiler/targets/nvidia/sm120/target.py",
     "class T:\n    def rewrite_lowered_tir(self, m): return m\n",
     "compiler/targets/nvidia/sm120/target.py",
     "class T:\n    def form_fused_regions(self, m): return m\n"),
    ("arch/no-tir-fusion", "compiler/core/passes/tir/lowering/fuse_pointwise.py",
     "def run(m): return m\n",
     "compiler/ops/fused/fuse_pointwise.py",
     "def run(m): return m\n"),
    ("arch/no-tir-fusion", "compiler/core/passes/tir/lowering/lower_q8.py",
     "def fuse_rms_norm_q8_nodes(nodes): return nodes\n",
     "compiler/ops/fused/fuse_quantized_activations.py",
     "def fuse_quantized_activations(m): return m\n"),
    ("arch/no-tir-fusion", "compiler/core/codegen/triton/programs/verify_projections.py",
     "def fuse_projections(nodes): return nodes\n",
     "compiler/core/codegen/triton/families/fused_blocks.py",
     "class FusedRegionCandidateProvider: pass\n"),
    ("arch/no-tir-fusion", "compiler/core/passes/tir/lowering/rewrite_q8.py",
     "from dataclasses import replace\ndef lower(m):\n    return [replace(n, attrs={'candidate': 'tir.q8'}) if n.op == 'tir.kernel' else n for n in m.nodes]\n",
     "compiler/core/passes/tir/lowering/align.py",
     "def align(m): return m\n"),
    ("arch/ftt-arch-boundary", FTT_ARCH + "hexagon/moe_hvx.h", "",
     FTT_ARCH + "hexagon/primitive_ops_hvx.h", ""),
    ("arch/ftt-arch-boundary", FTT_ARCH + "hexagon/detail/attention.hpp", "",
     FTT_ARCH + "hexagon/host_api.h", ""),
    ("arch/ftt-arch-boundary", FTT_ROOT + "include/ftt/kernels/matmul.h", "",
     FTT_ARCH + "hexagon/host_api.h", ""),
    ("arch/ftt-arch-boundary", FTT_ARCH + "canaan/primitive_ops_rvv.h", "",
     FTT_ARCH + "canaan/arch_types.h", ""),
    ("arch/ftt-arch-boundary", FTT_ARCH + "spacemit/ukernels_rvv.h", "",
     FTT_ARCH + "spacemit/arch_types.h", ""),
    ("arch/ftt-arch-boundary", FTT_ARCH + "riscv64/primitive_ops.h", "using tag = canaan_k230;\n",
     FTT_ARCH + "riscv64/vector.h", "// Copyright Canaan Inc.\nstruct riscv64_rvv {};\n"),
    ("arch/ftt-arch-boundary", FTT_ARCH + "riscv64/ukernels.h", "constexpr int k3 = 1;\n",
     FTT_ARCH + "riscv64/arch_types.h", "/* spacemit k3 note */\nstruct riscv64_rvv {};\n"),
    ("arch/ftt-arch-boundary", FTT_ARCH + "riscv64/primitive_ops_math.h",
     'const char *url = "https://example.invalid"; int k230 = 1;\n',
     FTT_ARCH + "riscv64/vector.h", 'const char *url = "https://example.invalid"; // k230\n'),
    ("arch/ftt-arch-boundary", FTT_ARCH + "riscv64/primitive_ops.h",
     "struct/**/k3 {};\n",
     FTT_ARCH + "riscv64/vector.h", "struct/*k3*/rvv_tag {};\n"),
    ("arch/ftt-arch-boundary", FTT_ARCH + "riscv64/primitive_ops.h",
     'const char *raw = R"( " // )"; int k3 = 0;\n',
     FTT_ARCH + "riscv64/vector.h", 'const char *raw = R"( " // )"; // k3\n'),
    ("arch/ftt-arch-boundary",
     "compiler/ops/norm/codegen/cpp/include/ftt/ops/norm/platforms/riscv64/rvv/rms_norm.h",
     "inline int k3_mode = 1;\n",
     "compiler/ops/norm/codegen/cpp/include/ftt/ops/norm/platforms/riscv64/rvv/ok.h",
     "// shared riscv64 rvv norm\ninline int rvv_mode = 1;\n"),
    (PURITY, "abi/memory/probe.py", 'variant = "sm120"\nfrom foo import qwen',
     "abi/memory/layout.py", 'variant = "linear"\n# qwen and sm120'),
    (PURITY, "io/wire_names.py", 'tag = "sm120_qwen4"\n',
     "io/wire_format.py", 'def load_tensor(key, *, device="cpu"): pass'),
    (PURITY, "compiler/core/passes/probe.py", 'def choose():\n    return "Qwen4"\n',
     "compiler/targets/vendor/probe.py", 'variant = "Qwen4"'),
    (PURITY, "ir/g32_decode.py", "", "ir/layout.py", 'name = "common"'),
    (PURITY, "compiler/core/stages.py", "from hardware.esp32 import config", "contracts/layout.py", "mode = 'generic'"),
    (TEMPLATE_PURITY, "compiler/core/codegen/triton/kernels/embedding/embedding/decode.py.jinja",
     '{% if platform == "ascend" %}x{% endif %}\n',
     "compiler/core/codegen/triton/kernels/embedding/embedding/platforms/ascend/decode.py.jinja",
     '{% if platform == "ascend" %}x{% endif %}\n'),
    (TEMPLATE_PURITY, "compiler/core/codegen/triton/families/templates/elementwise.py.jinja",
     "tl.inline_asm_elementwise('ptx')\n",
     "compiler/core/codegen/triton/families/templates/platforms/nvidia/elementwise.py.jinja",
     "tl.inline_asm_elementwise('ptx')\n"),
    (TEMPLATE_PURITY, "compiler/core/codegen/cpp/templates/entrypoints/call_graph.cpp.jinja",
     "cudaError_t err = cudaSuccess;\n",
     "compiler/core/codegen/cpp/templates/entrypoints/platforms/nvidia/launch.cpp.jinja",
     "cudaError_t err = cudaSuccess;\n"),
    (TEMPLATE_PURITY, "compiler/core/codegen/cpp/templates/shared/norm/norm_kernels.cpp.jinja",
     '{% include "kernels/norm/platforms/hexagon/local.cpp.jinja" %}\n',
     "compiler/core/codegen/cpp/templates/kernels/norm/platforms/hexagon/local.cpp.jinja",
     "#include <ftt/arch/hexagon/ukernels_norm.h>\n"),
    (SCHEDULE_PURITY, "compiler/core/codegen/triton/cost_model.py",
     'def score(target):\n    return 16 if getattr(target, "codegen_platform", None) == "amd" else 24\n',
     "compiler/core/codegen/triton/cost_model.py",
     "def score(target):\n    return target.hardware.compute.max_blocks_per_unit\n"),
    (SCHEDULE_PURITY, "compiler/core/codegen/triton/families/new_family.py",
     'def choose(target):\n    return 1 if getattr(target, "codegen_architecture", None) == "sm120" else 2\n',
     "compiler/core/codegen/triton/families/new_family.py",
     "def choose(target):\n    return target.hardware.compute.count\n"),
    (SCHEDULE_PURITY, "compiler/core/codegen/triton/implementation.py",
     "class TritonImplementationModel:\n    preferences: dict = {}\n",
     "compiler/core/codegen/triton/implementation.py",
     "class TritonImplementationModel:\n    implementations: tuple = ()\n"),
    (SCHEDULE_PURITY, "contracts/schedule_heuristics.py",
     'def pick(vendor):\n    return 64 if vendor == "nvidia" else 32\n',
     "contracts/schedule_heuristics.py",
     "def pick(compute):\n    return compute.warp_or_lane_width\n"),
    (SCHEDULE_PURITY, "compiler/ops/fused/fuse_regions.py",
     'def allow(target):\n    return target != "amd"\n',
     "compiler/ops/fused/fuse_regions.py",
     "def allow(profile):\n    return 'norm_rope' in profile.enabled_patterns\n"),
])
def test_architecture_rules(tmp_path, rule, path, source, allowed_path, allowed_source):
    (tmp_path / SOURCE).mkdir(parents=True, exist_ok=True)
    full_allowed = allowed_path if allowed_path.startswith("src/") else SOURCE + allowed_path
    full_path = path if path.startswith("src/") else SOURCE + path
    write(tmp_path, full_allowed, allowed_source)
    assert findings(tmp_path, rule) == []
    write(tmp_path, full_path, source)
    result = findings(tmp_path, rule)
    assert result and {item["path"] for item in result} == {full_path}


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
        SOURCE + "compiler/core/codegen/triton/families/bindings/attention/demo.py",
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
        SOURCE + "compiler/core/codegen/triton/families/bindings/attention/demo.py",
        "def attn_call(raw):\n"
        "    params = raw.get('parameters', {})\n"
        "    block_size = int(params.get('tile_kv', 32))\n"
        "    return {'tile_kv': block_size, 'k_tile': min(int(params.get('tile_k', 128)), raw['k'])}\n",
    )
    assert findings(tmp_path, SCHEDULE_PURITY) == []


def test_moved_ops_transforms_preserve_purity_and_verb_prefix_coverage(tmp_path):
    write(
        tmp_path,
        SOURCE + "compiler/ops/attention/fuse_rope.py",
        'def fuse_rope(target):\n    if target == "nvidia-sm120":\n        return 1\n    return 0\n',
    )
    write(
        tmp_path,
        SOURCE + "compiler/ops/attention/rewrite_rope.py",
        'def rewrite_rope(target):\n    if target == "nvidia-sm120":\n        return 1\n    return 0\n',
    )
    write(
        tmp_path,
        SOURCE + "compiler/ops/fused/fuse_demo.py",
        'def fuse_demo(target):\n    if target == "nvidia-sm120":\n        return 1\n    return 0\n',
    )
    abi_findings = findings(tmp_path, PURITY)
    core_findings = findings(tmp_path, "arch/core-purity")
    expected_paths = {
        "src/flagmega/compiler/ops/attention/fuse_rope.py",
        "src/flagmega/compiler/ops/attention/rewrite_rope.py",
        "src/flagmega/compiler/ops/fused/fuse_demo.py",
    }
    assert {item["path"] for item in abi_findings} == expected_paths
    assert {item["path"] for item in core_findings} == expected_paths

    write(
        tmp_path,
        SOURCE + "compiler/ops/attention/fusion.py",
        "def run(module):\n    return module\n",
    )
    verb_findings = findings(tmp_path, "taxonomy/transform-verb-prefix")
    assert any(item["path"].endswith("compiler/ops/attention/fusion.py") for item in verb_findings)
    assert not any(item["path"].endswith("compiler/ops/attention/fuse_rope.py") for item in verb_findings)


def test_kernel_layout_hygiene_catches_family_moved_into_wrong_valid_category(tmp_path):
    write(
        tmp_path,
        SOURCE + "compiler/ops/attention/codegen/triton/templates/dense_matmul/kernel.py.jinja",
        "# misplaced matmul family inside attention category\n",
    )
    hygiene_findings = findings(tmp_path, "arch/module-hygiene")
    assert any(
        "dense_matmul" in item["message"] and "outside its registered category" in item["message"]
        for item in hygiene_findings
    )

    write(
        tmp_path,
        SOURCE + "compiler/core/codegen/triton/kernels/attention/demo/kernel.py.jinja",
        "# operator template misplaced under core codegen\n",
    )
    core_findings = findings(tmp_path, "arch/module-hygiene")
    assert any(
        "compiler/ops/<category>/codegen/" in item["message"]
        for item in core_findings
    )

    write(
        tmp_path,
        SOURCE + "compiler/targets/nvidia/sm120.toml",
        '[[schedule_rules]]\nop_kind = "matmul"\ntile_m = 1\ntile_n = 16\ntile_k = 32\nnum_warps = 4\n'
        '[[fusion_rules]]\npattern = "norm_quant"\naction = "prefer"\nrationale = "demo"\n',
    )
    target_findings = findings(tmp_path, "arch/module-hygiene")
    assert any(
        "compiler/ops/<category>/codegen/platforms/" in item["message"]
        for item in target_findings
    )
    assert any(
        "compiler/ops/fused/codegen/platforms/" in item["message"]
        for item in target_findings
    )
