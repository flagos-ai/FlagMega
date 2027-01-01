# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from tests.integration.qwen3.helpers import config, tensor_specs

BENCHMARK = Path(__file__).resolve().parents[3] / "examples/02-qwen3-1.7b/benchmark"
with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(BENCHMARK))
    gate = runpy.run_path(str(BENCHMARK / "performance_gate.py"))
producer = runpy.run_path(str(BENCHMARK / "build_performance_artifact.py"))
compare_latency = gate["compare_latency"]


def test_generates_reproducible_bf16_checkpoint(tmp_path):
    import torch
    from flagmega.compiler.core.importer import DirectoryCheckpoint

    first = tmp_path / "first"
    second = tmp_path / "second"
    model_config = config()
    for path in (first, second):
        producer["generate_checkpoint"](path, model_config)

    base = DirectoryCheckpoint(first)
    repeat = DirectoryCheckpoint(second)
    assert json.loads((first / "config.json").read_text()) == model_config
    assert set(base.keys) == set(tensor_specs())
    for key, shape in tensor_specs().items():
        tensor = base.load_tensor(key)
        assert tensor.shape == shape
        assert tensor.dtype == torch.bfloat16
        assert torch.isfinite(tensor).all()
        assert torch.equal(tensor, repeat.load_tensor(key))

    weights = base.load_tensor("model.embed_tokens.weight")
    assert weights.min() < 0 < weights.max()
    assert weights.unique(dim=0).shape[0] == model_config["vocab_size"]


def test_build_performance_artifact_selects_single_token_decode(tmp_path, monkeypatch):
    from flagmega.runtime import GeneratedTirPagedAttentionModelModule, load

    build_artifact = producer["build_artifact"]
    monkeypatch.setitem(build_artifact.__globals__, "MODEL_CONFIG", config())
    artifact = tmp_path / "artifact"

    manifest = build_artifact(artifact, "nvidia-sm90")
    report = json.loads(producer["run_cli"]("query", "artifact", artifact, "--json", capture=True))

    assert manifest["metadata"]["numerical_contract"] == producer["PROFILE"]
    assert not any(item["candidate_id"] == "vectorization.last_axis" for item in manifest["selections"])
    assert report["result"]["launches"] == 1
    assert isinstance(load(artifact), GeneratedTirPagedAttentionModelModule)


def test_amd_gfx1100_single_token_decode_uses_one_cooperative_launch(tmp_path, monkeypatch):
    build_artifact = producer["build_artifact"]
    monkeypatch.setitem(build_artifact.__globals__, "MODEL_CONFIG", config())

    artifact = tmp_path / "artifact"
    build_artifact(artifact, "amd-gfx1100")
    report = json.loads(producer["run_cli"]("query", "artifact", artifact, "--json", capture=True))

    assert report["result"]["launches"] == 1


def test_amd_gfx1100_rotary_stays_ordinary_with_separate_rope_launches(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    producer["generate_checkpoint"](checkpoint, {**config(), "num_hidden_layers": 2})
    artifact = tmp_path / "artifact"
    run_cli = producer["run_cli"]
    run_cli("compile", "--model", checkpoint, "--full-model", "--shape-bucket-segment", 0,
            "--target", "amd-gfx1100", "--emit-executable", "--output", artifact)
    run_cli("verify", artifact / "ir" / "final.py", "--expect-stage", "bufferized_tir",
            "--expect-dialect", "bufferized_tir")
    run_cli("artifact", "verify", artifact)

    report = json.loads(run_cli("query", "artifact", artifact, "--json", capture=True))
    kernels = report["result"]["kernels"]
    assert any(kernel["program_kind"] == "ordinary" and "nn.rope" in kernel["semantic_ops"] for kernel in kernels)
    rotary, = (kernel for kernel in kernels if "nn.rotary_embedding" in kernel["semantic_ops"])
    assert rotary["program_kind"] == "ordinary"


def test_gate_measures_only_the_candidate(tmp_path, monkeypatch, capsys):
    run_gate = gate["run_gate"]
    namespace = run_gate.__globals__
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setitem(namespace, "target_for_device", lambda torch: "nvidia-sm90")
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda index: "NVIDIA H100 80GB HBM3"),
                            version=SimpleNamespace(hip=None, cuda="test"), __version__="test")
    monkeypatch.setitem(sys.modules, "torch", torch)
    artifact = tmp_path / "artifact"
    calls = []

    def build_artifact(output, target):
        assert output == artifact
        assert target == "nvidia-sm90"
        calls.append("build and verify")
        return {"target": target, "semantic_hash": "candidate"}

    def run_sample(path, mode):
        assert path == artifact
        calls.append(mode)
        return 228 if mode == "check" else 1.0

    monkeypatch.setitem(namespace, "build_artifact", build_artifact)
    monkeypatch.setitem(namespace, "run_sample", run_sample)
    result = tmp_path / "result.json"
    args = SimpleNamespace(baseline=BENCHMARK / "performance_baseline.json", candidate_revision="tree-head",
                           candidate_flagmega="mega-head", result_json=result)
    run_gate(args, tmp_path)
    assert calls == ["build and verify", "check", *(["measure"] * 5)]
    assert "tree-head" in capsys.readouterr().out
    report = json.loads(result.read_text())
    assert report["target"] == "nvidia-sm90"
    assert report["candidate_median_ms_per_token"] == 1.0



def test_numeric_gate_reports_first_nonfinite_token(tmp_path, monkeypatch):
    import torch
    from flagmega import runtime

    class Decode:
        def __init__(self):
            self.token = 0

        def create_state(self):
            return None

        def create_outputs(self):
            return torch.empty((1, 2)), torch.empty((1,), dtype=torch.int32)

        def prepare(self, *args, **kwargs):
            pass

        def run_into(self, logits, next_token, input_ids, state):
            self.token += 1
            logits.fill_(1.0 if self.token != 2 else float("nan"))
            next_token.zero_()

        def close(self):
            pass

    monkeypatch.setattr(runtime, "load", lambda *args, **kwargs: Decode())
    tensor, empty = torch.tensor, torch.empty
    monkeypatch.setattr(torch, "tensor", lambda *args, device=None, **kwargs: tensor(*args, **kwargs))
    monkeypatch.setattr(torch, "empty", lambda *args, device=None, **kwargs: empty(*args, **kwargs))
    decode = gate["decode"]
    monkeypatch.setitem(decode.__globals__, "CONTEXT", 2)
    monkeypatch.setitem(decode.__globals__, "STEPS", 1)
    with pytest.raises(RuntimeError, match="Non-finite logits at token 2"):
        decode(tmp_path, "check")


def test_rejects_unmeasured_hardware():
    path = BENCHMARK / "performance_baseline.json"
    with pytest.raises(ValueError, match="No performance baseline"):
        gate["load_baseline"](path, "amd-gfx1201", "")
    with pytest.raises(ValueError, match="No performance baseline"):
        gate["load_baseline"](path, "nvidia-sm90", "NVIDIA H800")


def test_compares_medians_against_baseline():
    baseline = [1.0, 1.2, 1.1, 1.2, 1.1]
    assert compare_latency(baseline, [1.2, 1.0, 1.1, 1.2, 1.1]) == (0, False)
    assert compare_latency(baseline, [1.25, 1.15, 1.2, 1.1, 1.15])[1] is False
    assert compare_latency(baseline, [1.35, 1.25, 1.3, 1.2, 1.25])[1] is True


def test_ignores_one_transient_latency_spike_per_revision():
    slowdown, regressed = compare_latency([1.0, 1.0, 1.0, 1.0, 5.0], [1.0, 1.0, 1.0, 1.0, 5.0])
    assert slowdown == pytest.approx(0)
    assert not regressed


def test_slowdown_at_the_limit_passes():
    slowdown, regressed = compare_latency([1.0] * 5, [1.1] * 5)
    assert slowdown == pytest.approx(0.1)
    assert not regressed


@pytest.mark.parametrize("invalid", [[1.0] * 4, [1.0] * 4 + [float("nan")], [float("inf")] + [1.0] * 4,
                                     [1.0] * 4 + [0.0], [-1.0] + [1.0] * 4])
def test_rejects_missing_or_invalid_measurements(invalid):
    with pytest.raises(ValueError):
        compare_latency([1.0] * 5, invalid)
