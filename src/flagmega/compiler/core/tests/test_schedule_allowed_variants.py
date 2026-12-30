# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for unified TOML allowed_variants dispatch and SM120 OOTB lowering."""

from __future__ import annotations
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources

import json
import subprocess
import sys

import pytest
import torch

from flagmega.compiler import Compiler
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import (
    TUNING_FILE_ENV,
    ScheduleTuningRule,
    ScheduleTuningTable,
    lookup_schedule_rule,
)
from flagmega.compiler.core.evaluator.backends.torch_backend import TorchEvaluator
from flagmega.ir import DType, F, Module, Placement, tensor_type, verify_module
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Machine, NvidiaSm120Target


def _compile_artifact(module, target_name: str, out_dir):
    from flagmega.artifacts import write_artifact

    compiled = Compiler(CompileOptions(target=target_name, codegen_backend="triton")).compile(module).module
    write_artifact(compiled, out_dir, target=target_name, emit_executable=True, codegen_backend="triton")
    return compiled, read_program_sources(out_dir)


def test_allowed_variants_selects_variant_and_tile_from_sm120_toml():
    hw = NvidiaSm120Target().hardware
    legal_nvfp4 = ("sm120_nvfp4_mma", "sm120_nvfp4_gemv", "local")

    r_decode = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=1, n=4096, k=4096, dtype=DType.BFLOAT16, weight_encoding="nvfp4"),
        allowed_variants=legal_nvfp4,
    )
    assert r_decode is not None and r_decode.variant == "sm120_nvfp4_gemv"

    r_prefill = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=64, n=4096, k=4096, dtype=DType.BFLOAT16, weight_encoding="nvfp4"),
        allowed_variants=legal_nvfp4,
    )
    assert r_prefill is not None and r_prefill.variant == "sm120_nvfp4_mma"
    assert (r_prefill.candidate.tile_m, r_prefill.candidate.tile_n, r_prefill.candidate.tile_k) == (64, 64, 128)

    r_w4a4 = lookup_schedule_rule(
        hw,
        ScheduleProblem(
            "matmul", m=4096, n=4096, k=4096, dtype=DType.BFLOAT16,
            weight_encoding="nvfp4", activation_encoding="nvfp4",
        ),
        allowed_variants=("sm120_nvfp4_mma_w4a4", "sm120_nvfp4_mma"),
    )
    assert r_w4a4 is not None and r_w4a4.variant == "sm120_nvfp4_mma_w4a4"
    assert (r_w4a4.candidate.tile_m, r_w4a4.candidate.tile_n, r_w4a4.candidate.num_stages) == (128, 128, 3)

    r_iq4_short = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=1, n=5120, k=5120, dtype=DType.BFLOAT16, weight_encoding="iq4_xs"),
        allowed_variants=("nvidia_dp4a", "local"),
    )
    assert r_iq4_short is not None and r_iq4_short.extra_param("dp4a_schedule") == "pipelined_cs"

    r_iq4_long = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=1, n=5120, k=17408, dtype=DType.BFLOAT16, weight_encoding="iq4_xs"),
        allowed_variants=("nvidia_dp4a", "local"),
    )
    assert r_iq4_long is not None and r_iq4_long.extra_param("dp4a_schedule") == "chunked_cs"

    r_attn_short = lookup_schedule_rule(
        hw, ScheduleProblem("attention", m=104, n=128, k=128, dtype=DType.BFLOAT16),
        allowed_variants=("sm120_flash", "local"),
    )
    assert r_attn_short is not None and r_attn_short.variant == "sm120_flash"
    assert (r_attn_short.candidate.tile_m, r_attn_short.candidate.tile_n) == (32, 64)

    r_attn_long = lookup_schedule_rule(
        hw, ScheduleProblem("attention", m=4096, n=128, k=128, dtype=DType.BFLOAT16),
        allowed_variants=("sm120_flash", "local"),
    )
    assert r_attn_long is not None and r_attn_long.variant == "sm120_flash"
    assert (r_attn_long.candidate.tile_m, r_attn_long.candidate.tile_n) == (64, 32)


def test_external_schedule_override_switches_variant_without_python_edits(tmp_path, monkeypatch):
    override = tmp_path / "override.toml"
    override.write_text(
        'schema = "flagmega.schedule-tuning/v1"\n\n'
        '[[rules]]\n'
        'target = "nvidia-sm120"\n'
        'op_kind = "matmul"\n'
        'variant = "sm120_nvfp4_gemv"\n'
        'dtype = "bfloat16"\n'
        'weight_encoding = "nvfp4"\n'
        'm_range = [16, 128]\n'
        'tile_m = 1\n'
        'tile_n = 4\n'
        'tile_k = 256\n'
        'num_warps = 4\n'
        'rationale = "Override M=64 to GEMV for testing"\n'
    )
    monkeypatch.setenv(TUNING_FILE_ENV, str(override))

    class Nvfp4M64(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (64, 256)))
            codes = self.input("codes", tensor_type("uint8", (256, 128)))
            scales = self.input("scales", tensor_type("uint8", (256, 16)))
            tscale = self.input("tscale", tensor_type("float32", (1, 1)))
            q = F.tensors.quantize(
                codes, scales, tscale,
                encoding="nvfp4", logical_dtype="bfloat16", logical_width=256, scale_block=(1, 16),
            )
            out = F.math.matmul(x, q, transpose_b=True)
            self.function("main", (x, codes, scales, tscale), (out,))

    mod = verify_module(
        Nvfp4M64(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    _, src = _compile_artifact(mod, "nvidia-sm120", tmp_path / "art_override")
    assert "# flagmega-kernel: quantized_matmul/sm120_nvfp4_gemv" in src


def test_query_schedule_cli_resolves_allowed_variants():
    run = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "query", "schedule",
            "--target", "nvidia-sm120", "--op-kind", "matmul", "--weight-encoding", "nvfp4",
            "--dtype", "bfloat16", "--m", "64", "--n", "4096", "--k", "4096",
            "--allowed-variants", "sm120_nvfp4_mma,sm120_nvfp4_gemv,local", "--json",
        ],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(run.stdout)
    assert payload["ok"] is True
    resolved = payload["result"]["resolved"]
    assert resolved["variant"] == "sm120_nvfp4_mma"


def test_sm120_default_placement_and_scalar_elementwise_vectorization():
    from flagmega.contracts.target import ModuleProfile

    opts = NvidiaSm120Machine().default_ftt_options()
    assert opts.placements == (Placement((1,), "x", "b"),)
    target = NvidiaSm120Target()
    assert target.codegen_architecture == "sm120"

    class DecodeGraph(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (1, 512)))
            y = F.math.add(x, x, name="small_add")
            big = self.input("big", tensor_type("bfloat16", (128, 512)))
            z = F.math.add(big, big, name="big_add")
            self.function("main", (x, big), (y, z))

    mod = DecodeGraph(
        dialect="high_level", stage="imported", entry="main",
        metadata={"scope": "text-decoder", "hidden_size": 512},
    ).build()
    profiled = target.for_profile(ModuleProfile.from_module(mod))
    assert profiled.options.placements == (Placement((1,), "x", "b"),)
    assert profiled.ordinary_decode is True
    assert profiled.prefer_scalar_vectorization(mod.node_map["small_add"], mod) is False
    assert profiled.prefer_scalar_vectorization(mod.node_map["big_add"], mod) is True


def test_w4a4_nvfp4_hoists_shared_dynamic_quantization_across_qkv(tmp_path):
    class SharedQkv(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (512, 256)))
            c1 = self.input("c1", tensor_type("uint8", (256, 128)))
            s1 = self.input("s1", tensor_type("uint8", (256, 16)))
            t1 = self.input("t1", tensor_type("float32", (1, 1)))
            c2 = self.input("c2", tensor_type("uint8", (256, 128)))
            s2 = self.input("s2", tensor_type("uint8", (256, 16)))
            t2 = self.input("t2", tensor_type("float32", (1, 1)))
            w1 = F.tensors.quantize(c1, s1, t1, encoding="nvfp4", logical_dtype="bfloat16", logical_width=256, scale_block=(1, 16))
            w2 = F.tensors.quantize(c2, s2, t2, encoding="nvfp4", logical_dtype="bfloat16", logical_width=256, scale_block=(1, 16))
            y1 = F.math.matmul(x, w1, transpose_b=True)
            y2 = F.math.matmul(x, w2, transpose_b=True)
            out = F.math.add(y1, y2)
            self.function("main", (x, c1, s1, t1, c2, s2, t2), (out,))

    mod = verify_module(
        SharedQkv(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    compiled, src = _compile_artifact(mod, "nvidia-sm120", tmp_path / "shared_qkv")
    sels = [s.candidate_id for s in compiled.selections if s.point_id.startswith("tir.")]
    assert sels.count("tir.quantize_nvfp4.sm120_dynamic") == 1
    assert sels.count("tir.quantized_matmul.sm120_nvfp4_mma_w4a4") == 2
    assert "sm120_nvfp4_mma_w4a4" in src


@pytest.mark.parametrize(("interleaved", "round_products"), [(False, False), (True, False), (False, True)])
def test_rope_evaluator_parity_and_sm120_compilation(tmp_path, interleaved, round_products):
    class RopeMod(Module):
        def forward(self):
            v = self.input("v", tensor_type("bfloat16", (32, 8, 64)))
            t = self.input("t", tensor_type("float32", (32, 2, 32)))
            out = F.nn.rope(v, t, interleaved=interleaved, round_products=round_products)
            self.function("main", (v, t), (out,))

    mod = verify_module(
        RopeMod(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    gen = torch.Generator().manual_seed(11)
    v = torch.randn((32, 8, 64), generator=gen).bfloat16()
    t = torch.randn((32, 2, 32), generator=gen).float()
    (actual,) = TorchEvaluator({}).run(mod, {"v": v, "t": t})
    work = v.dtype if round_products else t.dtype
    if interleaved:
        a, b = v.reshape(32, 8, 32, 2)[..., 0].to(work), v.reshape(32, 8, 32, 2)[..., 1].to(work)
        real = a * t[:, 0:1, :].to(work) - b * t[:, 1:2, :].to(work)
        imag = b * t[:, 0:1, :].to(work) + a * t[:, 1:2, :].to(work)
        expected = torch.stack((real, imag), dim=-1).reshape(32, 8, 64).to(v.dtype)
    else:
        a, b = v[..., :32].to(work), v[..., 32:].to(work)
        real = a * t[:, 0:1, :].to(work) - b * t[:, 1:2, :].to(work)
        imag = b * t[:, 0:1, :].to(work) + a * t[:, 1:2, :].to(work)
        expected = torch.cat((real, imag), dim=-1).to(v.dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    compiled, _ = _compile_artifact(mod, "nvidia-sm120", tmp_path / f"rope_{interleaved}_{round_products}")
    progs = compiled.metadata["kernel_program_partition"]
    assert any(p["grid"][0] == 32 for p in progs)


def test_layer_norm_multi_cta_tiling_on_sm120(tmp_path):
    class LnMod(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (64, 512)))
            s = self.input("s", tensor_type("bfloat16", (512,)))
            b = self.input("b", tensor_type("bfloat16", (512,)))
            out = F.nn.layer_norm(x, s, b, axis=-1, epsilon=1e-6, round_before_scale=True)
            self.function("main", (x, s, b), (out,))

    mod = verify_module(
        LnMod(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    compiled, _ = _compile_artifact(mod, "nvidia-sm120", tmp_path / "ln_sm120")
    progs = compiled.metadata["kernel_program_partition"]
    assert any(p["grid"][0] == 64 for p in progs)


def test_toml_extends_and_policy_thresholds(tmp_path):
    from flagmega.compiler.core.targets.hardware_model import load_hardware_model

    sm120 = load_hardware_model("nvidia-sm120")
    assert sm120.policy_thresholds.multi_cta_min_bytes == 32_768
    assert sm120.policy_thresholds.repack_avoid_min_bytes == 1024
    assert sm120.policy_thresholds.default_tensor_tile == 1024

    base = tmp_path / "base.toml"
    base.write_text(
        "[policy_thresholds]\n"
        "multi_cta_min_bytes = 65536\n"
        "default_tensor_tile = 512\n"
        "[[schedule_rules]]\n"
        'op_kind = "elementwise"\n'
        'variant = "local"\n'
        "tile_m = 1\ntile_n = 512\ntile_k = 1\nnum_warps = 2\n",
        encoding="utf-8",
    )
    child = tmp_path / "child.toml"
    child.write_text(
        'extends = "base.toml"\n'
        'target_name = "test-gpu"\n'
        'vendor = "test"\n'
        'arch = "v1"\n'
        'execution_model = "simt"\n'
        'default_backend = "triton"\n'
        'supported_backends = ["triton"]\n'
        "[compute]\n"
        'name = "sm"\n'
        "count = 16\n"
        "warp_or_lane_width = 32\n"
        "max_threads_per_block = 1024\n"
        "max_blocks_per_unit = 16\n"
        "[[memory]]\n"
        'name = "hbm"\n'
        "capacity_bytes = 1073741824\n"
        "bandwidth_gbps = 500.0\n"
        "alignment_bytes = 16\n"
        "[policy_thresholds]\n"
        "multi_cta_min_bytes = 16384\n"
        "[[schedule_rules]]\n"
        'op_kind = "elementwise"\n'
        'variant = "local"\n'
        "nbytes_range = [16384, 1048576]\n"
        "tile_m = 1\ntile_n = 1024\ntile_k = 1\nnum_warps = 4\n",
        encoding="utf-8",
    )
    loaded = load_hardware_model(child)
    assert loaded.policy_thresholds.multi_cta_min_bytes == 16_384
    assert loaded.policy_thresholds.default_tensor_tile == 512
    assert len(loaded.schedule_rules) == 2
    hit_big = lookup_schedule_rule(
        loaded, ScheduleProblem("elementwise", m=1, n=1, nbytes=32_768), variant="local",
    )
    hit_small = lookup_schedule_rule(
        loaded, ScheduleProblem("elementwise", m=1, n=1, nbytes=4096), variant="local",
    )
    assert hit_big is not None and hit_big.candidate.tile_n == 1024
    assert hit_small is not None and hit_small.candidate.tile_n == 512

    cyc = tmp_path / "cycle.toml"
    cyc.write_text('extends = "cycle.toml"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic TOML extends"):
        load_hardware_model(cyc)


def test_nbytes_and_elements_range_matching():
    table = ScheduleTuningTable(rules=(
        ScheduleTuningRule.from_data({
            "op_kind": "elementwise", "variant": "local",
            "nbytes_range": [32768, 1048576], "elements_range": [16384, 524288],
            "tile_m": 1, "tile_n": 1024, "tile_k": 1, "num_warps": 4,
        }),
    ))
    assert table.lookup_rules(
        "t", ScheduleProblem("elementwise", m=1, n=1, nbytes=65536, elements=32768), variant="local",
    )
    assert not table.lookup_rules(
        "t", ScheduleProblem("elementwise", m=1, n=1, nbytes=4096, elements=32768), variant="local",
    )
    assert not table.lookup_rules(
        "t", ScheduleProblem("elementwise", m=1, n=1, nbytes=65536, elements=1024), variant="local",
    )


def test_extra_params_whitelist_and_dead_rule_detection():
    from flagmega.contracts.schedule_tuning import find_shadowed_rules, validate_rule_extra_params

    ok_rule = ScheduleTuningRule.from_data({
        "op_kind": "matmul", "variant": "sm120_nvfp4_mma_w4a4",
        "tile_m": 128, "tile_n": 128, "tile_k": 128, "num_warps": 4,
        "extra_params": {"quant_rows_per_cta": 8, "quant_groups_per_tile": 32, "quant_num_warps": 4},
    })
    assert validate_rule_extra_params(ok_rule) == ()

    bad_key = ScheduleTuningRule.from_data({
        "op_kind": "matmul", "variant": "local",
        "tile_m": 1, "tile_n": 64, "tile_k": 32,
        "extra_params": {"typo_param": 1},
    })
    assert any("unknown extra_params key 'typo_param'" in err for err in validate_rule_extra_params(bad_key))

    bad_type = ScheduleTuningRule.from_data({
        "op_kind": "matmul", "variant": "local",
        "tile_m": 1, "tile_n": 64, "tile_k": 32,
        "extra_params": {"quant_rows_per_cta": True},
    })
    assert any("expected int, got bool" in err for err in validate_rule_extra_params(bad_type))

    broad = ScheduleTuningRule.from_data({
        "op_kind": "matmul", "variant": "v", "m_range": [1, 1024],
        "tile_m": 16, "tile_n": 64, "tile_k": 32,
    })
    shadowed = ScheduleTuningRule.from_data({
        "op_kind": "matmul", "variant": "v", "m_range": [16, 64],
        "tile_m": 32, "tile_n": 64, "tile_k": 32,
    })
    narrower_higher_spec = ScheduleTuningRule.from_data({
        "op_kind": "matmul", "variant": "v", "m_range": [16, 64], "k_range": [128, 128],
        "tile_m": 32, "tile_n": 64, "tile_k": 32,
    })
    assert find_shadowed_rules((broad, shadowed)) == ((1, 0),)
    assert find_shadowed_rules((broad, narrower_higher_spec)) == ()


def test_sm120_contiguous_m1_threshold_comes_from_toml():
    from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.projection import contiguous_dense_parameters
    from flagmega.compiler.core.targets.hardware_model import load_hardware_model

    hw = load_hardware_model("nvidia-sm120")

    def _check(n_val: int):
        class Proj(Module):
            def forward(self):
                x = self.input("x", tensor_type("bfloat16", (1, 256)))
                w = self.input("w", tensor_type("bfloat16", (n_val, 256)))
                y = F.math.matmul(x, w, transpose_b=True, reduction_order="relaxed", name="mm")
                self.function("main", (x, w), (y,))

        mod = Proj(dialect="high_level", stage="imported", entry="main", metadata={"execution_mesh": 1}).build()
        return contiguous_dense_parameters(mod.node_map["mm"], mod, hardware=hw)

    assert _check(128) is None
    wide = _check(256)
    assert wide is not None and wide["tile_m"] == 16 and wide["tile_n"] == 64


def test_schedule_rule_and_launch_geometry_cluster_size_and_num_blocks():
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        propose_ragged,
    )
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import apply_rule_launch_options
    from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation, TritonImplementationModel
    from flagmega.compiler.core.codegen.triton.programs.projection.kernel_program_launch import _build_program_launch
    from flagmega.errors import CodegenError, IRSchemaError
    from flagmega.ir import IRBuilder, LaunchGeometry
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    rule = ScheduleTuningRule.from_data({
        "op_kind": "matmul",
        "variant": "sm120_mma",
        "tile_m": 64,
        "tile_n": 64,
        "tile_k": 128,
        "num_warps": 4,
        "maxnreg": 128,
        "cluster_size": 2,
        "program_kind": "persistent",
        "num_blocks": 128,
        "ctas_per_sm": 2,
    })
    assert rule.candidate.cluster_size == 2
    assert rule.candidate.program_kind == "persistent"
    assert rule.candidate.num_blocks == 128
    assert rule.candidate.ctas_per_sm == 2
    roundtrip = ScheduleTuningRule.from_data(rule.to_data())
    assert roundtrip == rule
    toml_text = rule.to_toml_block(table_name="schedule_rules")
    assert "cluster_size = 2" in toml_text
    assert 'program_kind = "persistent"' in toml_text
    assert "num_blocks = 128" in toml_text
    assert "ctas_per_sm = 2" in toml_text

    with pytest.raises(ValueError, match="cluster_size"):
        ScheduleTuningRule.from_data({
            "op_kind": "matmul", "tile_m": 16, "tile_n": 16, "tile_k": 16, "cluster_size": 3,
        })
    with pytest.raises(ValueError, match="Ordinary program_kind cannot set num_blocks"):
        ScheduleTuningRule.from_data({
            "op_kind": "matmul", "tile_m": 16, "tile_n": 16, "tile_k": 16,
            "program_kind": "ordinary", "num_blocks": 64,
        })

    # LaunchGeometry v2 supports cluster_size and round-trips cleanly.
    geom = LaunchGeometry(cluster_size=4, base_candidate="tir.dense_matmul.mma")
    assert geom.variant == "cluster-4"
    assert LaunchGeometry.from_data(geom.to_data()) == geom
    with pytest.raises(IRSchemaError, match="cluster_size"):
        LaunchGeometry(cluster_size=3)

    # propose_ragged turns schedule rule launch options into persistent TaskLaunchRecipe + schedule_configured fact.
    bound = apply_rule_launch_options(rule, {"compute_num_warps": 4})
    builder = IRBuilder(dialect="high_level", stage="distribute")
    t = tensor_type("bfloat16", (64, 128))
    x = builder.var("x", t, id="x")
    w = builder.var("w", tensor_type("bfloat16", (128, 128)), id="w")
    y = builder.call("math.matmul", (x, w), t, id="y", attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (x, w), (y,))
    mod = builder.build(entry="main")
    impl = TritonImplementation("tir.dense_matmul.sm120_mma", "dense_matmul", "sm120_mma", {}, {})
    ctx = TritonCandidateContext(
        module=mod, target=None, projection_norm_matches={}, projection_logits_matches={},
        norm_consumer_matches={}, reusable_node_ids=frozenset(), cooperative_grid=False,
        implementation_model=TritonImplementationModel((impl,)),
    )
    proposal = propose_ragged(mod.node_map["y"], ctx, "dense_matmul", 256, implementations=(impl,),
                              semantic_parameters=bound)
    cand = proposal.candidates[0]
    assert cand.facts["schedule_configured"] is True
    assert cand.parameters["cluster_size"] == 2
    assert "_schedule_configured" not in cand.parameters
    recipe = TaskLaunchRecipe.from_data(cand.parameters["task_mapping"])
    assert recipe.program_kind.value == "persistent"
    assert recipe.max_ctas == 128
    assert recipe.ctas_per_sm == 2
    assert recipe.resolve(sm_count=128) == (128, 1, 1)

    # Program launch forwards cluster_size -> compile_options["num_ctas"] and rejects mismatches.
    launch = _build_program_launch(
        streams=None, device_completion={}, symbol="prog", segment=[], device_channels={},
        visited_events=[], warps=4,
        selected={"y": {"family": "dense_matmul", "variant": "sm120_mma", "parameters": {"cluster_size": 2}}},
        request={"calls": ["y"]}, task_owner=None,
        descriptor={"dynamic_argument_indices": [], "platform": "nvidia", "target": "nvidia-sm120"},
        grid=[128, 1, 1], external_writes={}, module=mod, contiguous_gdn=None,
        corex_local=False, corex_single_cta=False,
    )
    assert launch["compile_options"]["num_ctas"] == 2

    with pytest.raises(CodegenError, match="disagree on cluster_size"):
        _build_program_launch(
            streams=None, device_completion={}, symbol="prog", segment=[], device_channels={},
            visited_events=[], warps=4,
            selected={
                "y0": {"family": "dense_matmul", "variant": "a", "parameters": {"cluster_size": 2}},
                "y1": {"family": "dense_matmul", "variant": "b", "parameters": {"cluster_size": 4}},
            },
            request={"calls": ["y0", "y1"]}, task_owner=None,
            descriptor={"dynamic_argument_indices": [], "platform": "nvidia", "target": "nvidia-sm120"},
            grid=[128, 1, 1], external_writes={}, module=mod, contiguous_gdn=None,
            corex_local=False, corex_single_cta=False,
        )


def test_config_first_priority_overrides_cost_model_and_protects_configured_launch(tmp_path, monkeypatch):
    from flagmega.compiler.core.codegen.triton.cost_model import (
        CostContext,
        choose_best_implementation,
        choose_best_launch_geometry,
    )
    from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation, TritonImplementationModel
    from flagmega.ir import Candidate, IRBuilder, LaunchGeometry

    target = NvidiaSm120Target()
    builder = IRBuilder(dialect="high_level", stage="distribute")
    x = builder.var("x", tensor_type("bfloat16", (1, 128)), id="x")
    w = builder.var("w", tensor_type("bfloat16", (128, 128)), id="w")
    y = builder.call("math.matmul", (x, w), tensor_type("bfloat16", (1, 128)), id="y",
                     attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (x, w), (y,))
    mod = builder.build(entry="main")
    node = mod.node_map["y"]

    impl_hi = TritonImplementation(
        "tir.dense_matmul.packed_hi", "dense_matmul", "packed_hi",
        {"tile_n": 8, "packed_layout": True, "compute_num_warps": 4}, {}, priority=500,
    )
    impl_alt = TritonImplementation(
        "tir.dense_matmul.custom_alt", "dense_matmul", "custom_alt",
        {"tile_n": 4, "packed_layout": True, "compute_num_warps": 8}, {}, priority=10,
    )
    model = TritonImplementationModel((impl_hi, impl_alt), name="unit", use_cost_model=True)
    c_hi = Candidate(impl_hi.id, {"family": "dense_matmul", "variant": "packed_hi", **impl_hi.parameters}, {})
    c_alt = Candidate(impl_alt.id, {"family": "dense_matmul", "variant": "custom_alt", **impl_alt.parameters}, {})
    ctx = CostContext(mod, target, node, (c_hi, c_alt))

    # Without external config, priority hook / cost model picks high-priority packed_hi.
    assert choose_best_implementation(model, "dense_matmul", (c_hi.id, c_alt.id), ctx) == c_hi.id

    # Tier 2 external tuning file beats both priority hooks and roofline cost model.
    override = tmp_path / "ext_priority.toml"
    override.write_text(
        'schema = "flagmega.schedule-tuning/v1"\n\n'
        '[[rules]]\n'
        'target = "nvidia-sm120"\n'
        'op_kind = "matmul"\n'
        'variant = "custom_alt"\n'
        'dtype = "bfloat16"\n'
        'm_range = [1, 16]\n'
        'tile_m = 1\n'
        'tile_n = 4\n'
        'tile_k = 128\n'
        'num_warps = 8\n'
    )
    monkeypatch.setenv(TUNING_FILE_ENV, str(override))
    assert choose_best_implementation(model, "dense_matmul", (c_hi.id, c_alt.id), ctx) == c_alt.id

    # Configured candidates keep "default" launch geometry and are NOT silently rewritten by roofline.
    monkeypatch.delenv(TUNING_FILE_ENV, raising=False)
    base_impl = target.implementation_catalog("triton").implementations[0]
    configured_base = Candidate(
        base_impl.id,
        {"family": base_impl.family, "variant": base_impl.variant, **base_impl.parameters},
        {"schedule_configured": True, "launch_geometry": {"num_warps": (4, 8), "maxnreg": (64, 128)}},
    )
    launch_candidates = (
        Candidate("default", {}, {"owner": "implementation"}),
        Candidate(
            "alt",
            {"geometry": LaunchGeometry(num_warps=8, maxnreg=64, base_candidate=base_impl.id).to_data()},
            {"owner": "launch-geometry"},
        ),
    )
    assert choose_best_launch_geometry(mod, node, target, configured_base, launch_candidates) == "default"


def test_task_launch_recipe_split_k_and_cluster_size_alignment():
    from flagmega.abi.package.call_abi import dynamic_grid_expressions
    from flagmega.compiler.core.codegen.triton.layout.lowering_launch import _apply_launch_geometry
    from flagmega.errors import IRSchemaError, IRVerificationError
    from flagmega.ir import Candidate, IRBuilder, LaunchGeometry, SelectionPoint, SelectionRecord
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    from flagmega.ir.types.dim_expr import DimVar, Dimension, evaluate_dim

    # Default split_k=1 and cluster_size=1 stay omitted in serialized payload.
    plain = TaskLaunchRecipe(16, 4, "ordinary")
    assert set(plain.to_data()) == {"schema", "work_size", "tile_size", "program_kind", "max_ctas", "ctas_per_sm"}

    # Ordinary: split_k multiplies tasks and cluster_size rounds grid up to a multiple of cluster_size.
    ord_recipe = TaskLaunchRecipe(5, 1, "ordinary", split_k=2, cluster_size=4)
    assert ord_recipe.task_count == 10
    assert ord_recipe.grid_upper_bound == (12, 1, 1)
    assert ord_recipe.resolve(sm_count=128) == (12, 1, 1)
    assert TaskLaunchRecipe.from_data(ord_recipe.to_data()) == ord_recipe

    # Persistent: large work caps at cluster-aligned SM limit; small work rounds up to cluster_size.
    pers_large = TaskLaunchRecipe(1000, 1, "persistent", ctas_per_sm=1, cluster_size=4)
    assert pers_large.resolve(sm_count=170) == (168, 1, 1)
    pers_small = TaskLaunchRecipe(5, 1, "persistent", ctas_per_sm=1, cluster_size=4)
    assert pers_small.resolve(sm_count=170) == (8, 1, 1)
    pers_capped = TaskLaunchRecipe(1000, 1, "persistent", max_ctas=64, ctas_per_sm=1, cluster_size=4)
    assert pers_capped.resolve(sm_count=170) == (64, 1, 1)

    # Symbolic dynamic size: works for both ordinary dynamic_grid_expressions and persistent resolve().
    tokens = DimVar("tokens", 1, 64)
    sym_ord = TaskLaunchRecipe(tokens * 3, 1, "ordinary", split_k=2, cluster_size=4)
    exprs = dynamic_grid_expressions(sym_ord)
    assert exprs is not None
    assert evaluate_dim(Dimension.from_data(exprs[0]), {"tokens": 1}) == 8  # ceil_up(1*3*2, 4) == 8
    assert evaluate_dim(Dimension.from_data(exprs[0]), {"tokens": 2}) == 12  # ceil_up(2*3*2, 4) == 12
    assert sym_ord.grid_upper_bound == (384, 1, 1)

    sym_pers = TaskLaunchRecipe(tokens * 3, 1, "persistent", ctas_per_sm=1, cluster_size=4)
    assert sym_pers.resolve(sm_count=170, runtime_dims={"tokens": 1}) == (4, 1, 1)
    assert sym_pers.resolve(sm_count=170, runtime_dims={"tokens": 64}) == (168, 1, 1)

    # Invalid alignment or cluster_size rejected loudly.
    with pytest.raises(IRSchemaError, match="multiple of cluster_size"):
        TaskLaunchRecipe(100, 1, "persistent", max_ctas=6, cluster_size=4)
    with pytest.raises(IRSchemaError, match="cluster_size"):
        TaskLaunchRecipe(100, 1, "ordinary", cluster_size=3)

    # Lowering LaunchGeometry(cluster_size=4) propagates cluster_size into task_mapping and validates alignment.
    builder = IRBuilder(dialect="high_level", stage="select_tir")
    x = builder.var("x", tensor_type("bfloat16", (1, 16)), id="x")
    y = builder.call("nn.rms_norm", (x,), tensor_type("bfloat16", (1, 16)), id="y")
    builder.function("main", (x,), (y,))
    mod = builder.build(entry="main")
    geom = LaunchGeometry(cluster_size=4, base_candidate="tir.base")
    point = SelectionPoint(
        "launch.y", "launch",
        (Candidate("default", {}, {}), Candidate("c4", {"geometry": geom.to_data()}, {})),
        "default", owner="y",
    )
    selections = {"launch.y": SelectionRecord("launch.y", "c4", "manual", "unit")}
    params = {"task_mapping": TaskLaunchRecipe(100, 1, "persistent", max_ctas=64).to_data()}
    updates = _apply_launch_geometry(mod, mod.node_map["y"], point, selections, "tir.base", params)
    assert updates["kernel_cluster_size"] == 4
    assert params["task_mapping"]["cluster_size"] == 4

    bad_params = {"task_mapping": TaskLaunchRecipe(100, 1, "persistent", max_ctas=6).to_data()}
    with pytest.raises(IRVerificationError, match="incompatible cluster_size"):
        _apply_launch_geometry(mod, mod.node_map["y"], point, selections, "tir.base", bad_params)


def test_dispatch_is_mechanism_only_and_quantized_schedule_is_contract_driven():
    from flagmega.compiler.core.codegen.triton.families.selection import dispatch
    from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation
    from flagmega.compiler.ops.matmul.codegen.triton.quantized.schedule import (
        bind_dp4a_schedule,
        bind_gemv_schedule,
    )
    from flagmega.ir import Candidate, DimConst

    for removed in (
        "bind_dp4a_schedule",
        "bind_mma_schedule",
        "bind_gemv_schedule",
        "bind_flash_attention_schedule",
        "bind_conv2d_schedule",
    ):
        assert not hasattr(dispatch, removed)

    dp4a_impl = TritonImplementation(
        "tir.quantized_matmul.test_dp4a",
        "quantized_matmul",
        "test_dp4a",
        {},
        {
            "kernel_scheme": "dp4a_q8",
            "tile_n_ladder": [8, 4, 2, 1],
            "static_rows_range": [2, 4],
            "subwarp_k_alignment": 256,
            "bind_extra_params": ["dp4a_schedule", "exact_div"],
        },
    )
    dp4a_rule = ScheduleTuningRule.from_data({
        "op_kind": "matmul",
        "variant": "test_dp4a",
        "tile_m": 1,
        "tile_n": 4,
        "tile_k": 256,
        "num_warps": 4,
        "maxnreg": 64,
        "extra_params": {"dp4a_schedule": "pipelined_cs", "exact_div": False, "simt_k128_order": True},
    })
    bound = bind_dp4a_schedule(dp4a_impl, dp4a_rule, DimConst(3), 1024, 512, {}, require_full_warps=True)
    assert bound is not None
    _, work, params = bound
    assert work == 256
    assert params["static_rows"] == 3
    assert params["dp4a_schedule"] == "pipelined_cs"
    assert params["exact_div"] is False
    assert "simt_k128_order" not in params
    assert params["_schedule_signature"] == {"tile_n": 4, "tile_k": 256, "num_warps": 4, "maxnreg": 64}
    # Outside static_rows_range [2, 4] does not bind static_rows.
    bound_m5 = bind_dp4a_schedule(dp4a_impl, dp4a_rule, DimConst(5), 1024, 512, {}, require_full_warps=True)
    assert bound_m5 is not None and "static_rows" not in bound_m5[2]

    # _rule_parameter_match_score uses _schedule_signature regardless of op-specific parameter prefixes.
    cand = Candidate("tir.quantized_matmul.test_dp4a", params, {})
    assert dispatch._rule_parameter_match_score(cand, dp4a_rule) == (1, 1, 1, 1)

    gemv_impl = TritonImplementation(
        "tir.quantized_matmul.test_gemv",
        "quantized_matmul",
        "test_gemv",
        {},
        {"kernel_scheme": "nvfp4_gemv", "max_tile_k": 128, "tile_k_ladder": [48, 16]},
    )
    gemv_rule = ScheduleTuningRule.from_data({
        "op_kind": "matmul",
        "variant": "test_gemv",
        "tile_m": 1,
        "tile_n": 4,
        "tile_k": 256,
        "num_warps": 2,
    })
    gemv_bound = bind_gemv_schedule(gemv_impl, gemv_rule, DimConst(1), 64, 96, {})
    assert gemv_bound is not None
    assert gemv_bound[2]["gemv_tile_k"] == 48
    assert gemv_bound[2]["_schedule_signature"] == {"tile_n": 4, "tile_k": 48, "num_warps": 2, "maxnreg": None}
