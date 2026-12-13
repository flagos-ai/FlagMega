# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b-iq4/nvidia-h800"


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    # Other standalone examples use the same module names.
    monkeypatch.delitem(sys.modules, "benchmark", raising=False)
    monkeypatch.delitem(sys.modules, "numerics", raising=False)
    try:
        yield runpy.run_path(str(EXAMPLE / "performance_gate.py"))
    finally:
        sys.modules.pop("numerics", None)
        sys.modules.pop("benchmark", None)


def test_rejects_a_changed_gguf_shard(gate, tmp_path):
    checkpoint = tmp_path / gate["CHECKPOINT_SHARD"]
    checkpoint.write_bytes(b"fixture")
    hashes = {checkpoint.name: hashlib.sha256(b"fixture").hexdigest()}
    gate["verify_checkpoint"](checkpoint, hashes)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        gate["verify_checkpoint"](checkpoint, hashes)


def test_rejects_h100_even_with_the_same_compute_capability(gate):
    properties = SimpleNamespace(name="NVIDIA H100 80GB HBM3", multi_processor_count=132)
    torch = SimpleNamespace(
        version=SimpleNamespace(hip=None),
        cuda=SimpleNamespace(
            device_count=lambda: 1,
            get_device_capability=lambda _: (9, 0),
            get_device_properties=lambda _: properties,
        ),
    )
    with pytest.raises(ValueError, match="requires an H800"):
        gate["verify_device"](torch, {})


def test_latency_gate_uses_the_median_and_requires_all_runs(gate):
    compare = gate["compare_latency"]
    assert not compare([3.0, 4.0, 5.0], [4.0, 4.4, 6.0])
    assert compare([3.0, 4.0, 5.0], [4.0, 4.5, 6.0])
    with pytest.raises(ValueError, match="finite positive"):
        compare([3.0, 4.0, 5.0], [4.0, float("nan"), 6.0])


@pytest.mark.parametrize(("numerics_pass", "latency", "error"), [
    (False, 3.5, "numerics failed"),
    (True, 4.0, "performance regressed"),
    (True, 3.5, None),
])
def test_gate_verifies_numerics_before_timing(gate, tmp_path, monkeypatch, numerics_pass, latency, error):
    run_gate = gate["run_gate"]
    namespace = run_gate.__globals__
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(empty_cache=lambda: None), version=SimpleNamespace(cuda="test"), __version__="test",
    ))
    monkeypatch.setitem(namespace, "verify_device", lambda *args: "test")
    monkeypatch.setitem(namespace, "verify_checkpoint", lambda *args: None)
    monkeypatch.setitem(namespace, "evaluate_perplexity", lambda *args: {"finite": False})
    monkeypatch.setitem(namespace, "compare_perplexity", lambda *args: {"pass": numerics_pass})
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    calls = []

    def run(command, *, check):
        calls.append(command)
        if command[1] == str(EXAMPLE / "compile.py"):
            artifact = tmp_path / "artifact"
            artifact.mkdir()
            (artifact / "artifact.json").write_text(json.dumps({"target": "nvidia-sm90", "semantic_hash": "test"}))
        else:
            (tmp_path / "benchmark.json").write_text(json.dumps({
                **gate["WORKLOAD"],
                "prompts": {"128": {"runs": [{"decode_interval_ms": latency}] * 3}},
            }))

    monkeypatch.setattr(namespace["subprocess"], "run", run)
    args = SimpleNamespace(checkpoint=tmp_path / gate["CHECKPOINT_SHARD"],
                           candidate_revision="test", candidate_flagmega="test")
    if error:
        with pytest.raises(SystemExit, match=error):
            run_gate(args, tmp_path)
    else:
        run_gate(args, tmp_path)
    expected = [str(EXAMPLE / "compile.py")]
    if numerics_pass:
        expected.append(str(EXAMPLE / "benchmark.py"))
        assert "Maximum median slowdown 10%" in summary.read_text()
    assert [command[1] for command in calls] == expected
