# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify regression coverage."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession
from flagmega.runtime.host_staged.tests.test_dflash2_speculative_integration import FakeDrafter
from flagmega.runtime.host_staged.tests.test_dflash2_speculative_integration import FakeTarget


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

    from flagmega.runtime.host_staged import HostStagedMultiBucketRuntime

    tail_borrow = Mock(workspace_restore_pending=True)
    runtime = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    runtime._decode = SimpleNamespace(_tail_borrow=tail_borrow)
    stream = runtime._cuda_stream = object()
    runtime._restore_verify_workspace()
    tail_borrow.poll_workspace_restore.assert_called_once_with(stream=stream)

def test_off_card_fraction_counts_live_borrowed_expert_slots():
    from flagmega.runtime.host_staged import HostStagedMultiBucketRuntime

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

    from flagmega.serving.speculative import dflash2_speculative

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
    repo = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
    example = repo / "examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4"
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


def test_compiled_drafter_commit_after_uses_commit_stream_context(monkeypatch):
    from contextlib import contextmanager

    from flagmega.serving.speculative import compiled_drafter as cd_mod

    events = []

    class FakeStream:
        def wait_event(self, ev):
            events.append(("wait_event", ev))

    class FakeEvent:
        def record(self, stream):
            events.append(("record", stream))

    @contextmanager
    def fake_device_ctx(_torch, _dev):
        events.append(("device_ctx",))
        yield

    @contextmanager
    def fake_stream_ctx(s):
        events.append(("enter_stream", s))
        yield
        events.append(("exit_stream", s))

    monkeypatch.setattr(cd_mod, "device_namespace", lambda _t, _d: SimpleNamespace(stream=fake_stream_ctx))
    drafter = cd_mod.CompiledDFlash2DrafterRuntime.__new__(cd_mod.CompiledDFlash2DrafterRuntime)
    drafter.device = "cuda:0"
    drafter._commit_stream = FakeStream()
    drafter._done = FakeEvent()
    drafter._hal = SimpleNamespace(device_context=fake_device_ctx)
    drafter.commit_taps = lambda taps, pos: events.append(("commit_taps", pos))

    drafter.commit_after("ev_ready", torch.zeros((2, 4)), 10)
    assert events == [
        ("wait_event", "ev_ready"),
        ("device_ctx",),
        ("enter_stream", drafter._commit_stream),
        ("commit_taps", 10),
        ("exit_stream", drafter._commit_stream),
        ("record", drafter._commit_stream),
    ]
