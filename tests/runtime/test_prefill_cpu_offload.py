# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest
import torch

from flagmega.ir.formats.host_fp8 import q8_0_float_rows, staging_row_bytes




def test_device_offload_admission_and_active_slots(monkeypatch):
    from flagmega.runtime.memory.host_offload import (
        LOOKAHEAD_TOKEN_THRESHOLD,
        lookahead_threshold,
        cold_chunks,
        prefill_expert_admit,
    )

    monkeypatch.delenv("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", raising=False)
    assert LOOKAHEAD_TOKEN_THRESHOLD == lookahead_threshold() == 8192
    assert 2048 < lookahead_threshold()
    monkeypatch.delenv("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT", raising=False)
    monkeypatch.delenv("FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS", raising=False)
    assert prefill_expert_admit(511)
    assert not prefill_expert_admit(512)
    assert not prefill_expert_admit(2048)
    assert not prefill_expert_admit(8192)
    monkeypatch.setenv("FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS", "1536")
    assert prefill_expert_admit(1024)
    assert not prefill_expert_admit(1536)
    monkeypatch.setenv("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT", "1")
    assert not prefill_expert_admit(8)
    assert not prefill_expert_admit(8192)
    monkeypatch.setenv("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", "4096")
    assert lookahead_threshold() == 4096
    monkeypatch.setenv("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", "0")
    assert lookahead_threshold() == 8192
    snapshot = [~0, ~2, 3, ~6, ~39, ~39, 40]
    sources = dict(enumerate(range(0, 600, 100)))
    [(slots, mapping)] = cold_chunks(snapshot, sources, 6)
    assert slots == [0, 100, 300, 500]
    assert mapping == [0, 1, -1, 2, -1, 3, 0, 1, 3, 5]


@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning")
def test_packed_q8_gather_and_dequant_bits(tmp_path, monkeypatch):
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.q8_dequant import q8_0_rows_to_bf16
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable, ArtifactHostTokenEmbedding

    monkeypatch.setenv("FLAGMEGA_PLE_RAM", "1")
    rng = np.random.default_rng(308)
    packed = rng.integers(0, 256, (65, 136), dtype=np.uint8)
    files = [tmp_path / "left", tmp_path / "right"]
    files[0].write_bytes(b"header" + packed[:30].tobytes())
    files[1].write_bytes(packed[30:].tobytes())
    shards = [
        {"source": 0, "offset": 6, "nbytes": 30 * 136, "row_end": 30},
        {"source": 1, "offset": 0, "nbytes": 35 * 136, "row_end": 65},
    ]
    desc = {"shards": shards, "row_bytes": 136, "encoding": "q8_0", "host_dtype": "bfloat16",
            "multipliers": [1, 0], "sizes": [30, 35], "offsets": [0, 30], "host_shape": [1, 256]}
    tokens = torch.arange(2048, dtype=torch.int64)
    table = ArtifactHostLookupTable(files, desc, eos=0, heads_per_ngram=2)
    path = tmp_path / "embedding"
    path.write_bytes(packed.tobytes())
    embedding = ArtifactHostTokenEmbedding(
        path, {**desc, "host_shape": [1, 128], "padding_idx": 2, "offset": 0}, len(packed), pin_memory=False,
    )
    try:
        raw = torch.empty((len(tokens), 272), dtype=torch.uint8)
        decoded = torch.empty((len(tokens), 256), dtype=torch.bfloat16)
        table.gather_packed_batch_into(tokens, [0], raw)
        rows = np.stack([tokens.numpy() % 30, 30 + tokens.numpy() % 35], axis=-1)
        assert np.array_equal(raw.numpy().reshape(-1, 136), packed[rows.flatten()])
        for width in range(1, 9):
            table.gather_packed_batch_into(tokens[:width], [0], raw[:width])
            assert np.array_equal(raw[:width].numpy().reshape(-1, 136), packed[rows[:width].flatten()])
        q8_0_rows_to_bf16(raw, decoded)
        reference = q8_0_float_rows(packed[rows.flatten()], rows.size)
        assert decoded.view(torch.uint8).numpy().tobytes() == staging_row_bytes(reference, "bfloat16")
        legacy = torch.empty_like(decoded)
        table.gather_batch_into(tokens, [0], legacy)
        assert torch.equal(decoded.view(torch.int16), legacy.view(torch.int16))

        ids = tokens % len(packed)
        raw = raw[:, :136].contiguous()
        decoded = decoded[:, :128].contiguous()
        embedding.gather_packed_batch_into(ids, (), raw)
        q8_0_rows_to_bf16(raw, decoded)
        legacy = torch.empty_like(decoded)
        embedding.gather_batch_into(ids, (), legacy)
        assert torch.equal(decoded.view(torch.int16), legacy.view(torch.int16))
    finally:
        table.close()
        embedding.close()




def test_sparse_copy_ahead_reuses_matching_bank_slots():
    from flagmega.runtime.memory.host_offload import ColdExpertPrefillStager

    stager = object.__new__(ColdExpertPrefillStager)
    stager._prefetched = (7, [(3, 300), (0, 0), (2, 200)])
    stager.slot_bytes = 100
    stager.host_base = 1000
    stager.staging = [type("Bank", (), {"data_ptr": lambda self: 2000})()]
    copies = []
    stager._copy_to_device = lambda *args: copies.append(args)
    stream = type("Stream", (), {"cuda_stream": 5})()
    experts = [(0, 0), (1, 100), (3, 300), (4, 400)]
    cached = stager._reuse_copy_ahead(7, experts, stream)
    stager._submit_slot_copies(0, [source for _, source in experts], stream, cached)
    assert experts[:2] == [(3, 300), (0, 0)]
    assert copies == [(2200, 1100, 100, 5), (2300, 1400, 100, 5)]


@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning")
def test_q8_triton_kernel_in_cpu_interpreter():
    from triton.runtime.interpreter import InterpretedFunction

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.q8_dequant import _unpack_q8_rows

    rng = np.random.default_rng(901)
    packed = rng.integers(0, 256, (3, 136), dtype=np.uint8)
    packed.reshape(-1, 34)[:5, :2] = np.array([0, 0x8000, 1, 0x7e00, 0x7c00], dtype="<u2").view(np.uint8).reshape(-1, 2)
    output = torch.empty((3, 128), dtype=torch.uint16)
    InterpretedFunction(_unpack_q8_rows.fn)[(2,)](torch.from_numpy(packed), output, output.numel(), 256)
    expected = staging_row_bytes(q8_0_float_rows(packed, len(packed)), "bfloat16")
    assert output.numpy().tobytes() == expected


def test_cold_dense_graph_replays_or_falls_back(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton import staged_launch

    captured = []
    replayed = []
    fail = False

    class Graph:
        def capture_begin(self, *, capture_error_mode):
            assert capture_error_mode == "thread_local"
            if fail:
                raise RuntimeError("capture unavailable")

        def capture_end(self):
            captured.append("end")

        def replay(self):
            replayed.append(True)

    cuda = SimpleNamespace(CUDAGraph=Graph, stream=lambda stream: nullcontext())
    monkeypatch.setattr(staged_launch, "_torch", lambda: SimpleNamespace(cuda=cuda))

    cache = {}
    for _ in range(2):
        assert staged_launch._replay_dense_segment(cache, object(), 2, 5, captured.append)
    assert captured == [2, 3, 4, "end"]
    assert replayed == [True, True]
    fail = True
    for _ in range(2):
        assert not staged_launch._replay_dense_segment(cache, object(), 5, 8, captured.append)
    assert captured == [2, 3, 4, "end"]
    assert cache[(5, 8)] is None


def test_cold_dense_segments_respect_offload_boundaries(monkeypatch):
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton import runtime, triton_submission

    events = []

    def replay(graphs, stream, begin, end, launch):
        events.append(("dense", begin, end))
        return True

    compute = SimpleNamespace(cuda_stream=1)
    prepared = SimpleNamespace(
        _bank_stream=compute, _bank_gather_schedule=(), _pool_values={},
        _prepared=[None] * 14, codegen={"dynamic_argument_indices": ()}, runtime_binding={"signature": ()},
        _cold_prefill_graphs=lambda *args: {},
    )

    def stage(index, stream, launch):
        events.append(("stage", index))
        return False

    stager = SimpleNamespace(
        begin_prefill=lambda *args: None, end_prefill=lambda: None,
        groups={5: (0, None, (None, None, None), ())}, launch=stage,
    )
    monkeypatch.setattr(triton_submission, "_replay_dense_segment", replay)
    runtime.TritonCallGraphRuntime._launch_cold_staged(prepared, stager, (), 1, None, active_tokens=2048)
    assert events == [("dense", 0, 5), ("stage", 5), ("dense", 11, 14)]



def test_cold_prefill_graph_cache_retains_sixteen_shapes(monkeypatch):
    from collections import OrderedDict
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime

    monkeypatch.delenv("FLAGMEGA_DISABLE_BATCH_LAUNCH", raising=False)
    runtime = SimpleNamespace(_cold_dense_graphs=OrderedDict(), _step_graph_enabled=lambda: True,
                              _step_graph_key=lambda torch, compute, arguments: ())
    compute = SimpleNamespace(cuda_stream=123)
    lookup = TritonCallGraphRuntime._cold_prefill_graphs

    tokens = (19, 32, 38, 98, 128, 1024, 2048, 256, 512, 64, 192, 4096, 8192, 16384, 129, 37)
    for size in tokens:
        assert lookup(runtime, compute, (), (), 123, size, ()) is None
    for size in tokens:
        assert lookup(runtime, compute, (), (), 123, size, ()) == {}
    assert lookup(runtime, compute, (), (), 123, 38, ()) == {}
    assert lookup(runtime, compute, (), (), 123, 513, ()) is None
    assert [key[0] for key in runtime._cold_dense_graphs] == [32, 98, *tokens[4:], 38, 513]


def test_packed_prefill_reuses_borrowed_staging():
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.q8_dequant import q8_0_rows_to_bf16
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    count, width, stride = 6, 128, 136
    raw = torch.arange(count * stride, dtype=torch.int32).to(torch.uint8).view(count, stride)
    offsets = raw.view(count, -1, 34)
    offsets[..., :2] = torch.tensor([0x00, 0x3c], dtype=torch.uint8)
    raw_source = torch.zeros(256 + count * width * 2, dtype=torch.uint8)
    raw_source[256:256 + raw.numel()].copy_(raw.flatten())
    destination = torch.empty_like(raw_source)
    output = destination[256:].view(torch.bfloat16).view(count, width)
    borrowed = torch.empty(2 * stride + 19, dtype=torch.uint8)
    staging = borrowed[19:]
    runtime = SimpleNamespace(_staged_rows=((SimpleNamespace(packed_token_bytes=stride), {}),))
    ids = torch.zeros(count, dtype=torch.int32)
    layout = ((0, count * 4, torch.int32, (count,)),
              (256, raw_source.numel(), torch.bfloat16, (count, width)))
    expected = torch.empty_like(output)
    q8_0_rows_to_bf16(raw, expected)
    for _ in range(2):
        HostStagedDecodeEntry._commit_packed_prefill_rows(runtime, raw_source, destination, layout, ids,
                                                    (output,), (True,), staging)
        assert torch.equal(staging, raw[-2:].flatten())
        assert torch.equal(output, expected)


def test_direct_prefill_taps_need_no_auxiliary_allocation(monkeypatch):
    from flagmega.runtime.programs import multi_bucket_runtime

    entry = object.__new__(multi_bucket_runtime.HostStagedMultiBucketRuntime)
    entry._small_t_bucket_id = "decode"
    entry._descriptors = {
        "decode": {"metadata": {"dflash_tap_layers": (1,)}},
        "prefill": {"metadata": {"prefill_taps_only": True}},
    }
    taps = torch.empty((8, 10240), dtype=torch.bfloat16)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: pytest.fail("Allocated a duplicate output."))
    assert entry._prefill_auxiliary_nbytes(8, bucket="prefill", external_taps=True) == 0
    actual, = entry._prefill_auxiliaries(8, bucket="prefill", direct_taps=taps)
    assert actual is taps
