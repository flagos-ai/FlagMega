# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Buckets regression coverage."""

from contextlib import nullcontext
from types import SimpleNamespace
import pytest
import torch
from flagmega.ir.schemas.shape_bucket import bucket_index_for, shape_bucket_specs


def test_speculative_bucket_is_explicit_only():
    declaration = {
        "schema": "flagmega.shape-bucket/v2",
        "enable": True,
        "buckets": [
            {"id": "decode", "ranges": {"tokens": [1, 1]}},
            {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
            {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
            {"id": "prefill", "ranges": {"tokens": [257, 8192]}},
        ],
    }
    specs = shape_bucket_specs(declaration)
    assert specs[1].role == "speculative_verify"
    assert bucket_index_for(specs, 1) == 0
    assert bucket_index_for(specs, values={"tokens": 8}) == 2
    assert bucket_index_for(specs, 8192) == 3

def test_verify_head_weights_use_dp4a3_readonly_roots():
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_dense_m8 import head_plane_views
    from flagmega.ir import DType
    from flagmega.ir.bufferization.descriptor import BufferDescriptor
    from flagmega.ir.bufferization.mem_span import MemSpan
    from flagmega.ir.bufferization.physical_buffer import PhysicalBuffer
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    vocab, hidden = 248320, 2048
    key = "lm_head.weight"
    buffers = []
    for field, dtype, width, offset in (
        ("codes", DType.UINT8, hidden, 47513600),
        ("scales", DType.FLOAT16, hidden // 32, 556072960),
    ):
        name = f"{key}.{field}"
        span = MemSpan(PhysicalBuffer(name, "rdata", vocab * width * dtype.itemsize, 256, start=offset))
        root = BufferDescriptor(name, dtype, (vocab, width), (width, 1), "rdata", 256, span,
                                weight_key=name, role="readonly_data")
        alias = root.subview(f"{name}.reshard.logits", dtype=dtype, shape=root.shape, strides=root.strides,
                             byte_offset=0, byte_size=root.nbytes, role="sharded_view")
        buffers.extend((alias, root))

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._decode = SimpleNamespace(
        _config={"vocab_size": vocab}, buffer_plan=SimpleNamespace(buffers=buffers),
        ir_module=SimpleNamespace(metadata={
            "dflash_head_key": key, "hidden_size": hidden, "int8_head_weight_layout": "int8_dp4a_3_3_2",
        }),
    )
    slab = torch.empty(buffers[-1].offset + buffers[-1].nbytes, dtype=torch.uint8)
    runtime._readonly = SimpleNamespace(tensor=slab)
    blocks = vocab * hidden // 32
    plane_word_offsets = (0, 2 * blocks, 3 * blocks, 4 * blocks, 6 * blocks)
    for i, start in enumerate(plane_word_offsets, 1):
        slab[buffers[1].offset + 4 * start:buffers[1].offset + 4 * start + 4].view(torch.int32).fill_(i)
    slab[buffers[-1].offset:buffers[-1].offset + 2].view(torch.float16).fill_(0.5)

    packed, scales = runtime.verify_head_weights()
    assert packed.shape == (vocab, hidden)
    assert scales.shape == (vocab, hidden // 32)
    assert packed.data_ptr() == slab.data_ptr() + buffers[1].offset
    assert scales.data_ptr() == slab.data_ptr() + buffers[-1].offset
    assert scales[0, 0].item() == 0.5
    planes = head_plane_views(packed)
    assert [plane.numel() for plane in planes] == [2 * blocks, blocks, blocks, 2 * blocks, 2 * blocks]
    assert [plane[0].item() for plane in planes] == [1, 2, 3, 4, 5]

@pytest.mark.parametrize("prompt_size,with_taps", [(1024, True), (2048, True), (2048, False), (3072, True)])
def test_prefill_auxiliaries_reuse_borrowed_workspace(prompt_size, with_taps, monkeypatch):
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._verify_bucket_id = "verify"
    runtime._verify_head = None
    runtime._cuda_stream = object()
    runtime._host_submission = nullcontext
    runtime._borrowed_prefill_workspace = True
    runtime.last_bucket_id = None
    runtime.max_prefill_tokens = 2048
    runtime.ir_module = SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)})
    runtime.manifest = {}
    runtime._prefill_bucket_ids = ("prefill_short", "prefill")
    runtime._descriptors = {
        bucket: {"ranges": {"tokens": [minimum, maximum]}, "workspace_nbytes": nbytes,
                 "workspace_pools": {"workspace": {"offset": 0, "nbytes": nbytes, "alignment": 1}}}
        for bucket, minimum, maximum, nbytes in (
            ("prefill_short", 2, 1024, 32768), ("prefill", 1025, 2048, 4096),
        )
    }
    slab = torch.empty(64 * 1024 * 1024, dtype=torch.uint8)
    events, arguments, staging, borrowed = [], [], [], []
    bank = SimpleNamespace(nvfp4=SimpleNamespace(slot_bytes=256), cold_bytes=256)
    def borrow(nbytes):
        borrowed.append(slab.narrow(0, 0, nbytes))
        return borrowed[-1]

    decode = SimpleNamespace(
        ir_module=runtime.ir_module, _config={"vocab_size": 16}, _capacity=4096, _expert_bank=bank,
        _tail_borrow=SimpleNamespace(
            available_workspace_bytes=slab.numel(),
            borrow_workspace=borrow,
            release_workspace_async=lambda **kwargs: events.append(kwargs["wait_stream"]),
        ),
        ensure_kv_capacity=lambda *args: None,
        _ensure_prefill_staging=lambda *args, device_slab, **kwargs: staging.append(device_slab),
        _prefill_rows_host=lambda chunk, context, state, peak, slot: (None, chunk.numel(), slot),
        _prefill_rows_commit=lambda *args, **kwargs: (None, None),
        _prefill_arguments=lambda *args, dflash_outputs: dflash_outputs,
    )
    runtime._decode = decode
    runtime._runtimes = {bucket: SimpleNamespace(_pool_values={}) for bucket in runtime._prefill_bucket_ids}
    runtime._runtimes["decode"] = decode
    runtime._prefill_borrow_plans = runtime._build_prefill_borrow_plans()
    runtime.select_bucket = lambda dims: "prefill_short" if dims["tokens"] <= 1024 else "prefill"

    def submit(bucket, outputs, **kwargs):
        runtime.last_bucket_id = bucket
        taps, head = outputs
        taps.fill_(len(arguments) + 1)
        arguments.append((bucket, taps, head))

    runtime._submit = submit
    state = SimpleNamespace(length=0, context=[], history=[], next_history=[])
    taps = torch.empty((min(prompt_size, 2048), 10240), dtype=torch.bfloat16) if with_taps else None
    prompt = torch.zeros(prompt_size, dtype=torch.int64)

    def unexpected_allocation(*args, **kwargs):
        pytest.fail(f"unexpected torch.empty{args}")

    monkeypatch.setattr(torch, "empty", unexpected_allocation)
    runtime.prefill_into(None, None, prompt, state, dflash_taps_out=taps)
    assert state.length == prompt_size
    assert events == [runtime._cuda_stream]
    staging_end = staging[0].data_ptr() + staging[0].nbytes
    borrowed_end = borrowed[0].data_ptr() + borrowed[0].nbytes
    for bucket, chunk_taps, head in arguments:
        prefill = runtime.bucket_runtime(bucket)
        cold, *_ = prefill._active_cold_staging
        workspace = prefill._pool_values["workspace"]
        assert head.dtype == torch.float32 and head.shape == (chunk_taps.shape[0], 2048)
        assert head.data_ptr() >= staging_end >= cold.data_ptr() + cold.nbytes
        assert cold.data_ptr() >= workspace.data_ptr() + workspace.nbytes
        assert head.data_ptr() + head.nbytes <= borrowed_end
        if chunk_taps.shape[0] == min(prompt_size, 2048):
            assert head.data_ptr() + head.nbytes == borrowed_end
        if with_taps and prompt_size <= 2048:
            assert chunk_taps is taps
        else:
            assert staging_end <= chunk_taps.data_ptr() < head.data_ptr()
    if with_taps:
        if prompt_size > 2048:
            assert torch.all(taps[:1024] == 1) and torch.all(taps[1024:] == 2)
        else:
            assert torch.all(taps == 1)

def test_windowed_prefill_uses_external_tail_for_one_chunk():
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 16
    runtime._device = "cpu"
    runtime.max_prefill_tokens = 4096
    runtime._descriptors = {
        "decode": {"metadata": {"dflash_tap_layers": (20, 24, 28, 32, 36)}},
        "prefill": {"metadata": {"prefill_tap_window": 2048}},
    }
    runtime.select_bucket = lambda dims: "prefill"
    target = torch.empty((2048, 10240), dtype=torch.bfloat16)
    assert runtime._direct_prefill_taps(4096, target, chunk=4096) is target
    assert runtime._direct_prefill_taps(4096, target, chunk=1024) is None
    assert runtime._prefill_auxiliary_specs(4096, bucket="prefill") == (
        ((2048, 10240), torch.bfloat16), ((4096, 2048), torch.float32),
    )
    assert runtime._prefill_auxiliary_specs(4096, bucket="prefill", external_taps=True) == (
        ((4096, 2048), torch.float32),
    )

def test_prefill_chunks_fit_remaining_tail_space():
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime.max_prefill_tokens = 16384
    runtime._small_t_max = 16
    runtime._prefill_borrow_plans = {"prefill": {}}
    runtime.select_bucket = lambda dims: "prefill"
    runtime._dynamic_prefill_borrow_plan = lambda bucket, tokens, *, external_taps: {
        "total_bytes": tokens * (8 if external_taps else 16),
    }
    tail = SimpleNamespace(available_workspace_bytes=180000)
    assert runtime._prefill_chunk_size(16384, tail, direct_taps=True) == 16384
    assert runtime._prefill_chunk_size(16384, tail, direct_taps=False) == 8192
    assert runtime._prefill_chunk_size(262144, tail, direct_taps=False) == 8192
    assert runtime._prefill_chunk_size(16384, None, direct_taps=False) == 16384

@pytest.mark.parametrize("size,limit,capacity,require_logits,with_taps,replay", [
    (2, None, 256, False, True, True),
    (19, None, 256, False, True, True),
    (32, None, 256, False, True, True),
    (38, None, 256, False, True, True),
    (64, None, 256, False, True, True),
    (65, None, 256, False, True, False),
    (19, "0", 256, False, True, False),
    (19, None, 23, False, True, False),
    (19, None, 256, True, True, False),
    (19, None, 256, True, False, False),
])
def test_short_prefill_verify(size, limit, capacity, require_logits, with_taps, replay, monkeypatch):
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY
    from flagmega.runtime.backends.triton import verify_state_runtime as verify_state
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    monkeypatch.delenv("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", raising=False)
    if limit is not None:
        monkeypatch.setenv("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", limit)
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._cuda_stream = object()
    runtime._host_submission = nullcontext
    runtime._verify_bucket_id = "verify"
    runtime._borrowed_prefill_workspace = False
    runtime.max_prefill_tokens = 256
    runtime.select_bucket = lambda dims: "prefill_short"
    runtime.bucket_runtime = lambda bucket: SimpleNamespace(ir_module=SimpleNamespace(metadata={
        BINDING_KEY: {"role": "speculative_verify"}, "speculative_state_abi": 1, "verify_external_head": True,
    }))
    calls, batches = [], []
    logits, token = torch.full((1, 128), float("nan")), torch.empty(1, dtype=torch.int32)
    taps = torch.empty((size, 10240), dtype=torch.bfloat16) if with_taps else None

    def stage(ids, context, transaction, width, *, host_slot):
        assert ids.dtype == torch.int64 and ids.shape == (width,)
        batches.append((ids.tolist(), context.copy(), host_slot))
        return ids.to(torch.int32), ()

    runtime._decode = SimpleNamespace(
        ir_module=SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)}),
        _config={"vocab_size": 128}, _staged_rows=[], _capacity=capacity,
        _tail_borrow=SimpleNamespace(
            workspace_restore_pending=True,
            poll_workspace_restore=lambda **kwargs: calls.append(("restore", kwargs)),
        ),
        ensure_kv_capacity=lambda state, needed: calls.append(("capacity", needed)),
        _prefill_rows=stage, _ensure_prefill_staging=lambda *args, **kwargs: None,
        _prefill_rows_host=lambda ids, *args, **kwargs: (ids, ids.numel(), 0),
        _prefill_rows_commit=lambda ids, *args, **kwargs: (ids, ()),
        _prefill_arguments=lambda rt, ids, rows, logits, last, state, *, dflash_outputs: (
            ids, logits, last, *dflash_outputs,
        ),
    )
    state = SimpleNamespace(
        length=4, context=[89, 90], verify_buffers=None, verify_trace=object(),
        history=(torch.zeros(1),), next_history=(torch.ones(1),), history_swapped=False,
        gdn=SimpleNamespace(recurrent=object(), convolution=object()), paged=SimpleNamespace(seq_lens=object()),
        index=SimpleNamespace(kv_caches=object(), seq_lens=object(), block_table=object()),
        staged_token=object(), staged_token_value=90,
    )

    def submit(bucket, args, *, cuda_graph=True):
        ids, output_logits, last_token, target_taps, hidden = args
        calls.append((bucket, cuda_graph, state.length))
        target_taps.copy_(ids[:, None])
        hidden.copy_(ids[:, None])
        if bucket == "verify":
            assert output_logits is last_token is None
            assert target_taps is state.verify_buffers.outputs[0]
        else:
            output_logits.copy_(torch.arange(128))
            last_token.fill_(127)

    def head(hidden, seeds, output):
        calls.append(("head", seeds[:, 0].tolist()))
        assert hidden is state.verify_buffers.outputs[1]
        assert seeds is state.verify_buffers.seeds and output is state.verify_buffers.next_tokens_8
        output.copy_(hidden[:, 0] + torch.arange(8))

    def commit(*args, n_keep, pooled_ready):
        assert args == (state.gdn.recurrent, state.gdn.convolution, state.history[0], state.paged.seq_lens,
                        state.index.kv_caches, state.index.seq_lens, state.index.block_table, None, state.verify_trace)
        assert pooled_ready
        calls.append(("commit", n_keep))

    runtime._submit = submit
    submit_verify = runtime._submit_verify

    def submit_prebound(rt, state, transaction, ids, rows, target_taps):
        calls.append(("submit_verify", state.length))
        assert target_taps is transaction.outputs[0]
        submit_verify(rt, state, transaction, ids, rows, target_taps)

    runtime._submit_verify = submit_prebound
    runtime.bind_verify_head(head)
    monkeypatch.setattr(verify_state, "verify_commit_fused_960cta", commit)
    prompt = torch.arange(size, dtype=torch.int32)
    runtime.prefill_into(logits, token, prompt, state, dflash_taps_out=taps, require_logits=require_logits)

    assert state.length == 4 + size and state.context == [size - 2, size - 1]
    assert state.staged_token is state.staged_token_value is None
    if taps is not None:
        assert torch.equal(taps, prompt[:, None].expand_as(taps))
    if replay:
        padded = (size + 7) // 8 * 8
        expected = [("capacity", 4 + padded), ("restore", {"stream": runtime._cuda_stream})]
        history = [89, 90, *prompt.tolist()]
        for offset in range(0, size, 8):
            kept = min(8, size - offset)
            batch = prompt[offset:offset + kept].tolist() + [size - 1] * (8 - kept)
            assert batches[offset // 8] == (batch, history[offset:offset + 2], (offset // 8) % 2)
            expected.append(("submit_verify", 4 + offset))
            expected.append(("verify", True, 4 + offset))
            if offset + kept == size:
                expected.append(("head", [*batch[1:], batch[-1]]))
            expected.append(("commit", kept))
        assert calls == expected
        assert token.item() == size - 1 + (size - 1) % 8
        assert torch.isnan(logits).all()
        assert state.verify_buffers.pending is None and not state.verify_buffers.commit_in_flight
    else:
        assert calls == [("capacity", 4 + size), ("prefill_short", False, 4)]
        assert token.item() == 127 and torch.equal(logits[0], torch.arange(128))
