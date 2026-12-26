# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify regression coverage."""

import ast
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from flagmega.runtime.programs.dflash2_speculative import DFlash2SpeculativeSession
from tests.runtime.test_dynamic_shape_triton_e2e import cli
from tests.runtime.test_dflash2_speculative_integration import FakeDrafter
from tests.runtime.test_dflash2_speculative_integration import FakeTarget


def test_draft_policy_survives_generate_and_observes_live_residency(monkeypatch):
    calls = []
    target = FakeTarget(7, calls)
    target.supports_adaptive_verify = True
    target.off_card_expert_fraction = 0.0
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    drafter.draft_with_confidence = lambda anchor, pos: (drafter.draft(anchor, pos), [0.99] * 7)
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    session = DFlash2SpeculativeSession(target, drafter, max_context=8192)
    state = SimpleNamespace(length=0)
    policy = session.policy
    session.generate([3, 4], state, gen_len=3)
    assert policy.probability(0.99) > 0.99
    base = policy.base
    session.reset(state)
    assert policy.probability(0.99) == 0.99
    assert policy.base == base
    target.off_card_expert_fraction = 0.6
    session.prefill([3] * 4096, state)
    assert session.policy is policy
    assert policy.scale is None
    assert policy.base[-1] > base[-1]
    assert session.generate([3], state, gen_len=3)["token_ids"] == [11, 12, 42]
    assert session.policy is policy and policy.scale is not None

def test_verify_workspace_polls_for_returned_expert_slots():
    from unittest.mock import Mock

    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    tail_borrow = Mock(workspace_restore_pending=True)
    runtime = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    runtime._decode = SimpleNamespace(_tail_borrow=tail_borrow)
    stream = runtime._cuda_stream = object()
    runtime._restore_verify_workspace()
    tail_borrow.poll_workspace_restore.assert_called_once_with(stream=stream)

def test_off_card_fraction_counts_live_borrowed_expert_slots():
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    layout = SimpleNamespace(num_layers=4, num_experts=16)
    borrow = SimpleNamespace(active_borrowed_slots=0)
    small = SimpleNamespace(_expert_bank=SimpleNamespace(nvfp4=layout), _resident_expert_count=48, _tail_borrow=borrow)
    runtime = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    runtime._small_t_bucket_id = "small_t"
    runtime._runtimes = {"small_t": small}

    assert runtime.off_card_expert_fraction == 0.25
    borrow.active_borrowed_slots = 16
    assert runtime.off_card_expert_fraction == 0.5
    borrow.active_borrowed_slots = 0
    assert runtime.off_card_expert_fraction == 0.25

@pytest.mark.parametrize("gen_len", [1, 3, 11])
def test_generation_truncates_last_round_and_committed_prefix(gen_len):
    calls = []
    target = FakeTarget(7, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    state = SimpleNamespace(length=0)
    result = session.generate([5], state, gen_len=gen_len)
    expected = [11, *range(12, 19), 42, 12, 13]
    assert result["token_ids"] == expected[:gen_len]
    assert state.length == gen_len
    assert result["rounds"] == (gen_len + 6) // 8
    if gen_len == 11:
        assert ("verify", [42, *range(12, 19)], 9) in calls

@pytest.mark.parametrize("stop", [11, 13, 42])
def test_speculative_stream_stops_at_token_and_commits_only_delivered_prefix(stop):
    calls = []
    target = FakeTarget(2, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    state = SimpleNamespace(length=0)
    emitted = []

    def emit(token):
        emitted.append(token)
        return token == stop

    result = session.generate([5], state, gen_len=12, on_token=emit)
    expected = [11, 12, 13, 42]
    expected = expected[:expected.index(stop) + 1]
    assert result["token_ids"] == emitted == expected
    assert state.length == len(expected)
    commits = [call for call in calls if call[0] == "commit"]
    assert commits == ([("commit", len(expected) - 1, expected[1:], 1)] if stop != 11 else [])

def test_prefill_commits_only_window_tail():
    calls = []
    target = FakeTarget(7, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    state = SimpleNamespace(length=0)
    assert session.prefill([5] * 2050, state) == 11
    assert calls[-1] == ("prompt_taps", 2048, 2)

def test_speculative_warmup_requests_prefill_logits():
    calls, checked = [], []
    target = FakeTarget(7, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    session.logits.fill_(float("nan"))
    session.generate([3, 4], SimpleNamespace(length=0), gen_len=1, check_logits=checked.append)
    assert target.require_logits is True
    assert len(checked) == 1 and torch.equal(checked[0][0], torch.arange(32))

def test_adaptive_warmup_samples_every_width(monkeypatch):
    from itertools import count

    from flagmega.runtime.programs import dflash2_speculative

    calls = []
    target = FakeTarget(7, calls)
    target.supports_adaptive_verify = True
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    drafter.draft_with_confidence = lambda anchor, pos: (drafter.draft(anchor, pos), [0.99] * 7)
    ticks = count(1_000_000, 1_000_000)
    monkeypatch.setattr(dflash2_speculative, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    session = DFlash2SpeculativeSession(target, drafter)
    session.generate([3, 4], SimpleNamespace(length=0), gen_len=128, warmup_windows=True)
    widths = [len(call[1]) for call in calls if call[0] == "verify"]
    assert widths[:24] == [width for width in range(1, 9) for _ in range(3)]
    assert all(samples >= 1 for samples in session.policy._samples)

@pytest.mark.parametrize(("slots", "short_max"), [(None, None), (24, None), (32, 384), (48, None), (64, None)])
def test_example_dflash_flag_configures_compile(monkeypatch, tmp_path, slots, short_max):
    example = Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4"
    script = runpy.run_path(str(example / "compile.py"))
    submitted = []

    def run(command, root, env):
        submitted.append((command, env))
        return 17

    monkeypatch.setattr(sys, "argv", [
        "compile.py", "--checkpoint", str(tmp_path / "checkpoint"), "--output", str(tmp_path / "artifact"),
        "--enable-dflash2-verify", "--bufferize-opt-level", "fast",
        *(("--dynamic-expert-slots", str(slots)) if slots is not None else ()),
        *(("--prefill-short-max", str(short_max)) if short_max is not None else ()),
    ])
    monkeypatch.setenv("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX", "256")
    monkeypatch.delenv("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS", raising=False)
    script["main"].__globals__["run"] = run
    assert script["main"]() == 17
    (command, env), = submitted
    assert "--emit-executable" in command
    assert env["FLAGMEGA_QWEN4_DFLASH_VERIFY"] == "1"
    assert env["FLAGMEGA_QWEN4_DFLASH_TAPS"] == "20,24,28,32,36"
    assert command[command.index("--bufferize-opt-level") + 1] == "fast"
    assert env.get("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX") == (str(short_max) if short_max is not None else None)
    assert env["FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS"] == str(slots or 64)
    assert env["FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS"] == "8192"
    assert env["FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB"] == "14650"

def test_four_bucket_q6_artifact_keeps_ordinary_dispatch(tmp_path):
    from flagmega import ir

    class Projection(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8192)
            value = self.input("value", ir.tensor_type("float32", (tokens, 512)))
            weight = self.input("weight", ir.tensor_type("uint8", (128, 420)))
            scale = self.input("scale", ir.tensor_type("float32", (128, 2)))
            result = ir.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", output_data_type="float32",
            )
            hc8_value = self.input("hc8_value", ir.tensor_type("float32", (tokens, 8192)))
            hc8_codes = self.input("hc8_codes", ir.tensor_type("uint8", (260, 8192)))
            hc8_scales = self.input("hc8_scales", ir.tensor_type("float16", (260, 256)))
            hc8_down = ir.F.math.block_scaled_matmul(
                hc8_value, hc8_codes, hc8_scales, weight_block_n=1, weight_block_k=32,
                activation_quantization="none", output_data_type="float32", name="hc8_down",
            )
            shared = self.input("shared", ir.tensor_type("float32", (tokens, 2048)))
            routed = self.input("routed", shared.type)
            combined = ir.F.math.add(shared, routed, name="expert_add")
            wide = self.input("wide", ir.tensor_type("float32", (tokens, 16384)))
            first = ir.F.tensors.slice(wide, starts=(2048,), ends=(10240,), axes=(1,), name="slice8192")
            second = ir.F.tensors.slice(wide, starts=(10240,), ends=(14336,), axes=(1,), name="slice4096")
            converted = ir.F.tensors.cast(shared, "bfloat16", name="verify_cast")
            concat_left = self.input("concat_left", ir.tensor_type("float32", (tokens, 8192)))
            joined = ir.F.tensors.concat(concat_left, shared, axis=1, name="verify_concat")
            pad_source = self.input("pad_source", ir.tensor_type("float32", (tokens, 1536)))
            padded = ir.F.tensors.pad(pad_source, (0, 512), pad_value=1.0, name="verify_pad")
            self.function("main", (value, weight, scale, hc8_value, hc8_codes, hc8_scales, shared, routed, wide,
                                   concat_left, pad_source),
                          (result, hc8_down, combined, first, second, converted, joined, padded))

    buckets = [
        {"id": "decode", "ranges": {"tokens": [1, 1]}},
        {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
        {"id": "prefill", "ranges": {"tokens": [257, 8192]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]
    metadata = {"shape_bucket": {"schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": buckets}}
    module = Projection(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"

    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--emit-executable")
    cli("artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    prefill = manifest["buckets"][2]
    for name, width in (("slice8192", 8192), ("slice4096", 4096)):
        spec = next(spec for spec in prefill["codegen"]["kernels"] if name in spec["calls"])
        recipe = TaskLaunchRecipe.from_data(spec["launch_recipe"])
        assert recipe.tile_size == 1024
        assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 2048}) == (2 * width, 1, 1)
    verify = manifest["buckets"][-1]
    assert verify["role"] == "speculative_verify"
    assert verify["execution_mode"] == "cuda_graph"
    hc8_launches = [spec["grid"] for spec in verify["codegen"]["kernels"] if "hc8_down" in spec["calls"]]
    assert hc8_launches == [[17, 16, 1], [17, 1, 1]]
    kernels = verify["codegen"]["kernels"]
    for name, width in (("slice8192", 128), ("slice4096", 64), ("expert_add", 64),
                        ("verify_cast", 64), ("verify_concat", 160), ("verify_pad", 32)):
        assert any(spec["grid"] == [width, 1, 1] and any(call.startswith(name) for call in spec["calls"])
                   for spec in kernels), (name, [(spec["calls"], spec["grid"]) for spec in kernels])
    sources = [artifact / record["source"] for record in verify["codegen"]["program_sources"]]
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8

    entries = {
        node.func.id: node
        for path in sources
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in ("q6_k_q8_1_prepare_m8", "q6_k_dp4a_m8")
    }
    assert entries.keys() == {"q6_k_q8_1_prepare_m8", "q6_k_dp4a_m8"}
    from inspect import signature

    for name, call in entries.items():
        kernel = getattr(verify_dense_m8, name)
        signature(kernel.fn).bind(*call.args, **{kw.arg: kw.value for kw in call.keywords})

def test_compact_moe_verify_launches_match_tuned_schedule(tmp_path, monkeypatch):
    from flagmega import ir
    from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
    from flagmega.runtime.hal.nvidia.hal import NvidiaDeviceHal

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    bank = nvfp4_bank(NVFP4ExpertLayout(1, 256, 8, 2048, 512, 24))

    class MoE(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8192)
            roots = tuple(self.input(name, ir.tensor_type(root.dtype, root.shape))
                          for name, root in bank.roots.items() if name != "stage_base")
            ids = self.input("ids", ir.tensor_type("int32", (tokens, 8)))
            scores = self.input("scores", ir.tensor_type("float32", (tokens, 8)))
            hidden = self.input("hidden", ir.tensor_type("float32", (tokens, 2048)))
            result = ir.F.nn.routed_experts_nvfp4_grouped(
                *roots, ids, scores, hidden, layer_id=0, intermediate_dim=512, name="routed",
            )
            last = self.input("last", ir.tensor_type("float32", (1, 2048)))
            logits = ir.F.math.silu(last, name="lm_head")
            token = ir.F.nn.greedy_sample(logits)
            self.function("main", (*roots, ids, scores, hidden, last), (logits, token, result))

    declaration = {
        "schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": [
            {"id": "decode", "ranges": {"tokens": [1, 1]}},
            {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
            {"id": "prefill", "ranges": {"tokens": [257, 8192]}},
            {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
        ],
    }
    module = MoE(dialect="high_level", stage="imported", entry="main",
                 metadata={"shape_bucket": declaration, "speculative_state_abi": 1,
                           "dflash_tap_layers": (20, 24, 28, 32, 36)}).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"

    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120", "--emit-executable")
    cli("artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    assert [bucket["id"] for bucket in manifest["buckets"]] == ["decode", "prefill_short", "prefill", "verify"]
    verify = manifest["buckets"][-1]
    assert verify["execution_mode"] == "cuda_graph"
    codegen = verify["codegen"]
    all_kernels = codegen["kernels"]
    kernels = [spec for spec in all_kernels if "routed" in spec["calls"]]
    assert [spec["grid"] for spec in kernels] == [[x, 1, 1] for x in (1, 4, 8, 288, 16, 216, 36, 16, 36, 64)]
    assert [spec.get("stream_index", 0) for spec in kernels] == [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert [i for i, spec in enumerate(kernels) if spec.get("fork_gather")] == [1]
    assert [i for i, spec in enumerate(kernels) if spec.get("join_gather")] == [6]
    assert [spec.get("launch_pdl", False) for spec in kernels] == [i not in (1, 6) for i in range(10)]

    call, = (spec for spec in codegen["runtime_binding"]["call_abi"]["kernel_calls"] if spec["call"] == "routed")
    groups, = (workspace["buffers"][0]["abi"] for workspace in call["workspaces"] if workspace["formal"] == "groups")
    assert groups["scalar_dtype"] == "int32"
    assert groups["local_capacity_shape"][0] >= 258
    scratch = {w["formal"]: w["buffers"][0]["abi"] for w in call["workspaces"]}
    assert scratch["parts"]["local_capacity_shape"] == [64, 2048]
    assert scratch["parts"]["scalar_dtype"] == "float32"
    assert scratch["compact_stage"]["local_capacity_shape"] == [24 * bank.nvfp4.slot_bytes]

    entries = (
        "route_compact_plan_m8", "gather_cold_compact_m8", "quantize_rows",
        "grouped_project_compact_m8", "quantize_activated_m8", "grouped_project_compact_m8",
        "grouped_project_compact_m8", "quantize_activated_m8", "grouped_project_compact_m8",
        "combine_compact_m8",
    )
    sources = {record["symbol"]: artifact / record["source"] for record in codegen["program_sources"]}
    lowered = ir.load_module(artifact / verify["ir_path"], expected_stage="bufferized_tir",
                             expected_dialect="bufferized_tir")
    assert lowered.metadata["verify_external_head"]
    assert len(lowered.function_map[lowered.entry].outputs) == 1
    assert all("lm_head" not in call for spec in all_kernels for call in spec["calls"])
    assert all("argmax" not in spec["entry_symbol"] for spec in all_kernels)
    hal = NvidiaDeviceHal()
    context = hal.triton_program_context(lowered)
    for i, (spec, entry) in enumerate(zip(kernels, entries, strict=True)):
        tree = ast.parse(sources[spec["entry_symbol"]].read_text())
        launch, = (node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == entry)
        constants = {arg.arg: ast.literal_eval(arg.value) for arg in launch.keywords}
        if i == 0:
            assert constants["PROJECT_TILES"] is True
            counts = ast.dump(launch.args[9])
        elif entry == "gather_cold_compact_m8":
            assert constants["COPY_WARPS"] == 4
        elif entry == "grouped_project_compact_m8":
            gate_up = i in (3, 6)
            expected = dict(COLD=i >= 6, GATE_UP=gate_up, BN=64, BK=512, WARPS_N=4, STAGES=1)
            if i == 3:
                expected.update(BN=32, STAGES=3, PAIRED_GATE=True)
            if i == 5:
                expected.update(BN=32, BK=256, WARPS_N=2, STAGES=3, OUTER_STAGES=1)
            if i == 6:
                expected.update(BK=256, STAGES=2, FUSED_GATE=True)
            else:
                expected["PDL"] = True
            assert constants == expected
        elif entry == "quantize_activated_m8":
            assert len(launch.args) == 6
            assert ast.dump(launch.args[-1]) == counts
            assert constants == {"COLD": i >= 6}

        assert spec["num_warps"] == (2 if i == 5 else 4)
        contract = hal.build_resource_contract(spec, "nvidia-sm120")
        _, options = hal.triton_program_options(lowered, "nvidia-sm120", "cuda:0", spec, spec["grid"], contract, context)
        assert options["num_warps"] == spec["num_warps"]
        assert options.get("launch_pdl", False) == (i not in (1, 6))
        if i >= 2:
            assert options["enable_fp_fusion"] is False
        if entry == "grouped_project_compact_m8":
            assert options["num_stages"] == {3: 3, 5: 3, 6: 2}.get(i, 1)
            assert options.get("maxnreg") == {3: 168, 6: 128}.get(i)
