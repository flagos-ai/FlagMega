# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for synchronous per-kernel fault and NaN/Inf trace analysis."""

from __future__ import annotations

import json
import types
from pathlib import Path

import torch

from flagmega.analyze import TRACE_SCHEMA, render_trace_report, run_trace_analysis
from flagmega.cli import main as cli_main
from flagmega.runtime.backends.triton.prepared import PreparedKernel


def _write_demo_artifact(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "flagmega.artifact/v3",
        "buckets": [
            {
                "id": "prefill",
                "codegen": {
                    "kernels": [
                        {
                            "symbol": "flagmega_invocation_0",
                            "entry_symbol": "flagmega_main_program_0",
                            "calls": ["rms_norm_0"],
                            "call_path": ["layer_0_call"],
                        },
                        {
                            "symbol": "flagmega_invocation_1",
                            "entry_symbol": "flagmega_main_program_1",
                            "calls": ["update_kv_0"],
                            "call_path": ["layer_3_call"],
                        },
                    ],
                },
                "sections": [
                    {
                        "name": "codegen.program.flagmega_main_program_0",
                        "path": "programs/p0.py",
                    },
                    {
                        "name": "codegen.program.flagmega_main_program_1",
                        "path": "programs/p1.py",
                    },
                ],
            },
        ],
    }
    (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _fake_prepared(name: str, grid: tuple[int, int, int]) -> PreparedKernel:
    obj = object.__new__(PreparedKernel)
    obj.compiled_kernel = types.SimpleNamespace(name=name)
    obj.grid = grid
    return obj


class _FakeRuntime:
    def __init__(self, kernels, *, fail_on: int | None = None, nan_on: int | None = None):
        self._kernels = kernels
        self._fail_on = fail_on
        self._nan_on = nan_on
        self.closed = False

    def create_state(self):
        return {}

    def create_outputs(self):
        return torch.zeros((1, 8), dtype=torch.float32), torch.zeros((1, 1), dtype=torch.int64)

    def prefill_into(self, logits, token, prompt, state, *, require_logits=True):
        buf = torch.ones((4,), dtype=torch.float32)
        for idx, kernel in enumerate(self._kernels, 1):
            if self._nan_on == idx:
                buf[0] = float("nan")
            kernel._launch((buf, logits), stream=None, grid=kernel.grid)
        logits[0, 3] = 5.0

    def close(self, *, synchronize=True):
        self.closed = True


def _install_fake_backend(monkeypatch, *, fail_on: int | None = None, nan_on: int | None = None):
    sync_calls: list[str] = []

    def fake_launch(self, arguments, *, stream, grid):
        if fail_on is not None and self.compiled_kernel.name == f"flagmega_main_program_{fail_on - 1}":
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return None

    def fake_sync(_torch, device):
        sync_calls.append(str(device))

    kernels = [
        _fake_prepared("flagmega_main_program_0", (32, 1, 1)),
        _fake_prepared("flagmega_main_program_1", (1, 1, 1)),
    ]
    runtime = _FakeRuntime(kernels, fail_on=fail_on, nan_on=nan_on)
    monkeypatch.setattr(PreparedKernel, "_launch", fake_launch)
    monkeypatch.setattr("flagmega.runtime.hal.synchronize_device", fake_sync)
    monkeypatch.setattr("flagmega.runtime.load", lambda *a, **kw: runtime)
    return runtime, sync_calls


def test_analyze_trace_ok_and_report(tmp_path, monkeypatch):
    artifact = _write_demo_artifact(tmp_path / "art")
    runtime, syncs = _install_fake_backend(monkeypatch)
    orig_launch = PreparedKernel._launch

    doc = run_trace_analysis(artifact, device="cpu", prompt_tokens="10,20,30", trust_verified=True)
    assert PreparedKernel._launch is orig_launch
    assert runtime.closed is True
    assert doc.status == "ok"
    assert doc.total_launches == 2
    assert len(syncs) == 2
    assert doc.launches[0].calls == ("rms_norm_0",)
    assert doc.launches[1].program_source == "programs/p1.py"
    assert doc.outputs_summary["logits_finite"] is True
    assert doc.outputs_summary["top5"][0]["token"] == 3

    data = doc.to_data()
    assert data["schema"] == TRACE_SCHEMA
    report = render_trace_report(doc)
    assert "flagmega_main_program_0" in report
    assert "Top Slowest Launches" in report


def test_analyze_trace_isolates_fault_kernel(tmp_path, monkeypatch):
    artifact = _write_demo_artifact(tmp_path / "art")
    _install_fake_backend(monkeypatch, fail_on=2)
    orig_launch = PreparedKernel._launch

    doc = run_trace_analysis(artifact, device="cpu", prompt_len=4)
    assert PreparedKernel._launch is orig_launch
    assert doc.status == "fault"
    assert doc.total_launches == 1
    assert doc.fault is not None
    assert doc.fault.call_index == 2
    assert doc.fault.entry_symbol == "flagmega_main_program_1"
    assert doc.fault.calls == ("update_kv_0",)
    assert doc.fault.call_path == ("layer_3_call",)
    assert doc.fault.program_source == "programs/p1.py"
    assert "illegal memory access" in doc.fault.error_message
    report = render_trace_report(doc)
    assert "## Fault" in report
    assert "update_kv_0" in report


def test_analyze_trace_isolates_first_nonfinite_launch(tmp_path, monkeypatch):
    artifact = _write_demo_artifact(tmp_path / "art")
    _install_fake_backend(monkeypatch, nan_on=2)

    doc = run_trace_analysis(artifact, device="cpu", prompt_len=4, check_nan=True)
    assert doc.status == "nonfinite"
    assert doc.first_nonfinite is not None
    assert doc.first_nonfinite.index == 2
    assert doc.first_nonfinite.entry_symbol == "flagmega_main_program_1"
    assert doc.first_nonfinite.nonfinite_arg_indices == (0,)


def test_analyze_trace_max_calls_and_cli_validation(tmp_path, monkeypatch, capsys):
    artifact = _write_demo_artifact(tmp_path / "art")
    _install_fake_backend(monkeypatch)

    doc = run_trace_analysis(artifact, device="cpu", prompt_len=4, max_calls=1)
    assert doc.status == "ok"
    assert doc.total_launches == 1

    rc = cli_main(["analyze", "trace", "--artifact", str(artifact), "--device", "cpu", "--prompt-len", "4", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "analyze.trace"
    assert payload["trace"]["status"] == "ok"
    assert payload["trace"]["total_launches"] == 2


def test_analyze_trace_multi_bucket_keying(tmp_path, monkeypatch):
    root = tmp_path / "art_multi"
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "flagmega.artifact/v3",
        "buckets": [
            {
                "id": "small_t",
                "codegen": {
                    "kernels": [
                        {"symbol": "inv_s0", "entry_symbol": "flagmega_main_program_0", "calls": ["small_op"]},
                    ],
                },
                "sections": [{"name": "codegen.program.flagmega_main_program_0", "path": "programs/s0.py"}],
            },
            {
                "id": "prefill",
                "codegen": {
                    "kernels": [
                        {"symbol": "inv_p0", "entry_symbol": "flagmega_main_program_0", "calls": ["prefill_op"]},
                    ],
                },
                "sections": [{"name": "codegen.program.flagmega_main_program_0", "path": "programs/p0.py"}],
            },
        ],
    }
    (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    runtime, _ = _install_fake_backend(monkeypatch)
    runtime.last_bucket_id = "prefill"

    doc = run_trace_analysis(root, device="cpu", prompt_len=4, max_calls=1)
    assert doc.launches[0].bucket_id == "prefill"
    assert doc.launches[0].calls == ("prefill_op",)
    report = render_trace_report(doc)
    assert "Top Kernels by Total Time" in report

