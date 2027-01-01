# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prefill regression coverage."""

from flagmega.runtime.host_staged import prefill_rows as host_prefill_rows

from contextlib import nullcontext
from types import SimpleNamespace
import pytest
import torch
from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession
from flagmega.runtime.host_staged.tests.test_dflash2_speculative_integration import FakeDrafter
from flagmega.runtime.host_staged.tests.test_dflash2_speculative_integration import FakeTarget


@pytest.mark.parametrize("size", [19, 38])
def test_short_prefill_and_decode_replay_one_graph(size, monkeypatch):
    from collections import OrderedDict
    from contextlib import contextmanager
    from threading import RLock

    from flagmega.ir.schemas.shape_bucket import BINDING_KEY
    from flagmega.runtime.host_staged.decode_entry import HostStagedDecodeEntry
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
    from flagmega.runtime.host_staged import HostStagedMultiBucketRuntime

    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", raising=False)
    events = []
    active = None

    class Graph:
        def replay(self):
            events.append("replay")
            self.launch()

    @contextmanager
    def capture(graph, *, stream):
        nonlocal active
        assert active is None
        events.append("capture")
        active = graph
        try:
            yield
        finally:
            active = None

    stream = SimpleNamespace(cuda_stream=1, device="cpu", wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    graph_runtime = object.__new__(BaseCallGraphRuntime)
    graph_runtime._bank_stream = stream
    graph_runtime._can_capture_backend = lambda: True
    graph_runtime._step_graphs = OrderedDict()
    graph_runtime.graph_replay_count = 0
    graph_runtime._seen_step_graph_keys = OrderedDict()
    graph_runtime._materialize_dynamic_tensor_descriptors = lambda args: ()
    decode = object.__new__(HostStagedDecodeEntry)
    decode._staged_rows = []
    decode._device = "cpu"
    decode._staging_cuda = decode._staging_device = False
    decode._config = {"vocab_size": 128}
    decode._capacity = 256
    decode.ir_module = SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)})
    decode.ensure_kv_capacity = lambda state, needed: None
    decode._prefill_arguments = lambda rt, ids, rows, logits, last, state, *, dflash_outputs: (ids, *dflash_outputs)

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._cuda_stream = stream
    runtime._host_submission = nullcontext
    runtime._lock = RLock()
    runtime._verify_bucket_id = "verify"
    runtime._decode = decode
    runtime.bucket_runtime = lambda bucket: SimpleNamespace(ir_module=SimpleNamespace(metadata={
        BINDING_KEY: {"role": "speculative_verify"}, "speculative_state_abi": 1, "verify_external_head": True,
    }))
    state = SimpleNamespace(length=0, context=[100, 101], verify_buffers=None)
    submitted_states = []
    head_outputs = []

    def run(args):
        ids, taps, hidden = args
        # Observe the committed prefix as part of every replay.
        submitted_states.append((state.length, state.context.copy(), ids.tolist()))
        taps.copy_(ids[:, None])
        hidden.copy_(ids[:, None])

    def enqueue(args, **kwargs):
        assert active is not None
        active.launch = lambda: run(args)

    def eager(args):
        events.append("eager")
        run(args)

    def head(hidden, seeds, out):
        head_outputs.append(out)
        out.copy_(hidden[:, 0] + 1)

    from flagmega.runtime.offload import bank_capture

    graph_runtime._enqueue_external = enqueue
    monkeypatch.setattr(bank_capture, "enqueue_bank_eager", lambda _rt, args: eager(args))
    runtime._submit = lambda bucket, args: bank_capture.replay_bank_step_graph(graph_runtime, args)
    runtime.bind_verify_head(head)
    commits = []

    def commit_prefix(state, keep):
        commits.append((state.length, keep, submitted_states[-1][2][:keep]))

    runtime._commit_verify_prefix = commit_prefix
    prompt = list(range(size))
    logits = torch.empty((1, 128))
    next_token = torch.empty(1, dtype=torch.int32)
    expected_prefill = [(pos, prompt[max(0, pos - 2):pos] if pos else [100, 101],
                         prompt[pos:pos + 8] + [size - 1] * max(0, pos + 8 - size))
                        for pos in range(0, size, 8)]

    tokens = torch.empty(8, dtype=torch.int32)
    taps = torch.empty((8, 10240), dtype=torch.bfloat16)
    for attempt in range(2):
        events.clear()
        submitted_states.clear()
        commits.clear()
        state.length = 0
        state.context[:] = [100, 101]
        prompt_taps = torch.empty((size, 10240), dtype=torch.bfloat16)
        runtime.prefill_into(logits, next_token, prompt, state, dflash_taps_out=prompt_taps, require_logits=False)
        assert submitted_states == expected_prefill
        assert commits == [(pos, len(prompt[pos:pos + 8]), prompt[pos:pos + 8]) for pos in range(0, size, 8)]
        assert next_token.item() == size
        assert prompt_taps[:, 0].tolist() == prompt
        assert state.length == size and state.context == [size - 2, size - 1]
        assert events.count("eager") == events.count("capture") == (1 if attempt == 0 else 0)
        events.clear()
        prior_replays = graph_runtime.graph_replay_count
        for i in range(3):
            ids = list(range(size + i, size + i + 8))
            runtime.verify_into(logits, tokens, taps, ids, state)
            assert tokens.tolist() == [x + 1 for x in ids]
            assert taps[:, 0].tolist() == ids
            runtime.commit_verify(1, [tokens[0].item()], state)
            assert state.length == size + i + 1
            assert state.context == [size + i - 1, size + i]
        assert events == (["eager", "capture", "replay", "replay"] if attempt == 0 else ["replay"] * 3)
        assert graph_runtime.graph_replay_count - prior_replays == (2 if attempt == 0 else 3)
        assert graph_runtime.captured_graph_count == 2

    assert head_outputs == [state.verify_buffers.next_tokens_8, tokens, tokens, tokens] * 2

def test_verify_prefill_upload_reuses_device_storage_without_waiting_for_host_slot():
    from flagmega.runtime.host_staged.decode_entry import HostStagedDecodeEntry

    decode = object.__new__(HostStagedDecodeEntry)
    decode._device = "cpu"
    decode._staging_cuda = False
    decode._staged_rows = []
    original = torch.full((32,), 255, dtype=torch.uint8)
    device = torch.empty_like(original)
    # The stand-in event has no wait or record methods. Each upload owns its host source.
    transaction = SimpleNamespace(prefill_staging=((original, device, object()),))
    for offset in (0, 8):
        ids, rows = decode._prefill_rows(torch.arange(offset, offset + 8), [], transaction, 8, fresh_host=True)
        assert not rows and ids.data_ptr() == device.data_ptr()
        assert torch.equal(ids, torch.arange(offset, offset + 8))
        assert torch.all(original == 255)

def test_verify_staging_alternates_host_slots_with_one_device_address(monkeypatch):
    from flagmega.runtime.host_staged import decode_entry as host_staging
    from flagmega.runtime.host_staged.verify_transaction import VerifyTransaction

    events = []

    def event(*args):
        index = len(events)
        events.append(("new", index))
        return SimpleNamespace(
            query=lambda: ("record", index) not in events,
            synchronize=lambda: events.append(("wait", index)),
            record=lambda: events.append(("record", index)),
        )

    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(host_prefill_rows, "make_event", event)
    decode = object.__new__(host_staging.HostStagedDecodeEntry)
    decode._device = "cpu"
    decode._staging_cuda = False
    decode._staging_device = True
    decode._staged_rows = []
    transaction = VerifyTransaction((), torch.empty(1), 0, external_head=True)
    staged_ids = []
    for offset in (0, 8, 16, 24):
        ids, rows = decode._prefill_rows(torch.arange(offset, offset + 8), [], transaction, 8,
                                        host_slot=transaction.next_staging_slot())
        assert not rows and torch.equal(ids, torch.arange(offset, offset + 8))
        staged_ids.append(ids)
    assert all(ids is staged_ids[0] for ids in staged_ids)
    assert transaction.prefill_staging[0][0].data_ptr() != transaction.prefill_staging[1][0].data_ptr()
    assert [kind for kind, _ in events] == ["new", "new", "record", "record"]
    assert [slot for kind, slot in events if kind == "record"] == [0, 1]

@pytest.mark.gpu
@pytest.mark.nvidia
def test_verify_staging_uploads_packed_tables_together(monkeypatch):
    from flagmega.runtime.host_staged.decode_entry import HostStagedDecodeEntry
    from flagmega.runtime.host_staged.verify_transaction import VerifyTransaction
    from flagmega.runtime.memory.host_tables import q8_dequant

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    monkeypatch.setenv("FLAGMEGA_DISABLE_CUDA_GRAPH", "1")
    launches = []
    unpack = q8_dequant.q8_0_rows_to_bf16

    def record(packed, output):
        launches.append((packed.numel(), output.numel()))
        unpack(packed, output)

    def gather(width, bias):
        def packed(tokens, context, output):
            blocks = output.view(8, width // 32, 34)
            blocks[..., 0] = 0
            blocks[..., 1] = 60
            blocks[..., 2:] = (tokens + bias)[:, None, None]
        return SimpleNamespace(packed_token_bytes=width // 32 * 34, gather_packed_batch_into=packed)

    def gather_raw(tokens, context, output):
        output.copy_(tokens[:, None] + 6)

    monkeypatch.setattr(q8_dequant, "q8_0_rows_to_bf16", record)
    decode = object.__new__(HostStagedDecodeEntry)
    decode._device = "cuda:0"
    decode._staging_cuda = decode._staging_device = True
    decode.manifest = {"target": "nvidia-sm120"}
    decode._staged_rows = [
        (gather(32, 3), {"encoding": "q8_0", "host_dtype": "bfloat16", "host_shape": [1, 32]}),
        (SimpleNamespace(gather_batch_into=gather_raw), {"host_dtype": "bfloat16", "host_shape": [1, 64]}),
        (gather(64, 9), {"encoding": "q8_0", "host_dtype": "bfloat16", "host_shape": [1, 64]}),
    ]
    transaction = VerifyTransaction((), torch.empty(1, device="cuda"), 8 * 102, external_head=True)
    addresses = []
    for start in (0, 8, 16):
        tokens = torch.arange(start, start + 8)
        ids, rows = decode._prefill_rows(tokens, [], transaction, 8, host_slot=transaction.next_staging_slot())
        assert torch.equal(ids.cpu(), tokens)
        for row, bias in zip(rows, (3, 6, 9), strict=True):
            assert torch.equal(row.cpu(), (tokens + bias)[:, None].expand_as(row))
        addresses.append((ids.data_ptr(), *(row.data_ptr() for row in rows)))
    assert len(set(addresses)) == 1
    assert launches == [(8 * 102, 8 * 96)] * 3

@pytest.mark.parametrize(("accepted", "requires_callback"), [*((n, True) for n in range(8)), (2, False)])
def test_acceptance_commits_inputs_in_order(accepted, requires_callback):
    class SynchronousTarget(FakeTarget):
        def verify_into(self, logits, tokens, taps, draft, state):
            return super().verify_into(logits, tokens, taps, draft, state, on_taps=lambda *_: None)

    calls = []
    target_type = FakeTarget if requires_callback else SynchronousTarget
    target = target_type(accepted, calls)
    drafter = FakeDrafter(calls, target.ev_taps_ready if requires_callback else None)
    session = DFlash2SpeculativeSession(target, drafter)
    session.target_commit_stream = object()
    state = SimpleNamespace(length=1)
    session.reset(state)
    result = session.generate([3, 4], state, gen_len=accepted + 2)
    assert target.require_logits is False
    assert target.commit_stream is session.target_commit_stream
    assert drafter.commit_stream is None
    emitted = [*range(12, 12 + accepted), 42]
    assert result["token_ids"] == [11, *emitted]
    assert result["accepted_tokens"] == accepted
    assert result["drafted_tokens"] == 7
    assert result["acceptance_rate"] == accepted / 7
    assert result["rounds"] == 1
    assert result["tokens_per_round"] == accepted + 1
    assert state.length == 3 + accepted
    assert calls == [
        ("reset",), ("prefill", 2), ("note", [3, 4]), ("prompt_taps", 2, 0), ("draft", 11, 2),
        ("verify", list(range(11, 19)), 2), ("verify_taps", 2), ("commit", accepted + 1, emitted, 2),
        ("note", emitted),
    ]

@pytest.mark.parametrize("max_context", (32, 4096))
def test_session_keeps_prompt_tap_addresses_stable_for_prefill_replay(max_context):
    calls = []
    target = FakeTarget(0, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready), max_context=max_context)
    state = SimpleNamespace(length=0)
    prefill = target.prefill_into
    outputs = []

    def record(*args, dflash_taps_out, **kwargs):
        outputs.append(dflash_taps_out)
        prefill(*args, dflash_taps_out=dflash_taps_out, **kwargs)

    target.prefill_into = record
    for prompt in ([1, 2, 3], [4] * max_context, [7, 8], [9, 10, 11, 12]):
        session.reset(state)
        session.prefill(prompt, state)

    assert [tap.shape[0] for tap in outputs] == [3, min(max_context, 2048), 2, 4]
    assert len({tap.data_ptr() for tap in outputs}) == 1

def test_target_commit_is_submitted_before_the_next_draft_launch():
    calls = []
    target = FakeTarget(0, calls)
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    session = DFlash2SpeculativeSession(target, drafter)
    state = SimpleNamespace(length=0)
    result = session.generate([3, 4], state, gen_len=3)
    assert result["token_ids"] == [11, 42, 42]
    assert calls.index(("commit", 1, [42], 2)) < calls.index(("draft", 42, 3))
    assert calls.index(("draft", 42, 3)) < calls.index(("verify", [42, *range(12, 19)], 3))
    assert state.length == 4

def test_cuda_target_commit_is_submitted_after_draft_and_before_verify(monkeypatch):
    calls = []
    target = FakeTarget(0, calls)
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    session = DFlash2SpeculativeSession(target, drafter)
    session.target_commit_stream = object()
    monkeypatch.setenv("FLAGMEGA_DFLASH2_DEFER_COMMIT", "1")
    state = SimpleNamespace(length=0)
    result = session.generate([3, 4], state, gen_len=3)
    assert result["token_ids"] == [11, 42, 42]
    draft = calls.index(("draft", 42, 3))
    commit = calls.index(("commit", 1, [42], 2))
    verify = calls.index(("verify", [42, *range(12, 19)], 3))
    assert draft < commit < verify
    assert state.length == 4

def test_deferred_policy_observes_the_previous_round_before_choosing(monkeypatch):
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    monkeypatch.setenv("FLAGMEGA_DFLASH2_DEFER_COMMIT", "1")
    calls = []
    target = FakeTarget(0, calls)
    target.supports_adaptive_verify = True
    target._lazy_gdn_commit = True
    drafter = FakeDrafter(calls, target.ev_taps_ready)

    def draft(anchor, position, *, on_queued=None):
        return drafter.draft(anchor, position, on_queued=on_queued), [0.9] * 7

    drafter.draft_with_confidence = draft
    session = DFlash2SpeculativeSession(target, drafter)
    session.target_commit_stream = object()
    session.policy.observe = lambda *_: calls.append(("observe",))

    def choose(confidences, limit):
        calls.append(("choose", limit))
        return min(2, limit)

    session.policy.choose = choose
    assert session.generate([3, 4], SimpleNamespace(length=0), gen_len=3)["token_ids"] == [11, 42, 42]
    assert (calls.index(("draft", 42, 3)) < calls.index(("commit", 1, [42], 2))
            < calls.index(("observe",)) < calls.index(("choose", 1)))

def test_adaptive_session_caps_the_final_verification_and_accepts_full_prefix(monkeypatch):
    calls = []
    target = FakeTarget(7, calls)
    target.supports_adaptive_verify = True
    target.context_capacity = 7
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    drafter.draft_with_confidence = lambda anchor, pos: (drafter.draft(anchor, pos), [0.999] * 7)
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    session = DFlash2SpeculativeSession(target, drafter)
    result = session.generate([3, 4], SimpleNamespace(length=0), gen_len=6)
    assert result["token_ids"] == [11, 12, 13, 14, 15, 42]
    assert result["accepted_tokens"] == result["drafted_tokens"] == 4
    assert result["avg_T"] == 5
    assert calls[-4:] == [
        ("verify", [11, 12, 13, 14, 15], 2), ("verify_taps", 2),
        ("commit", 5, [12, 13, 14, 15, 42], 2), ("note", [12, 13, 14, 15, 42]),
    ]
