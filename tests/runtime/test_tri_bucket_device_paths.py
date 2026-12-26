# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tri-bucket host offload and device contracts."""

from __future__ import annotations
from types import SimpleNamespace
import torch


def test_sparse_prefill_d2d_admission_promotes_cold_and_skips_tail_shadows():
    import ctypes

    from flagmega.runtime.memory.host_offload import ColdExpertPrefillStager
    from flagmega.runtime.memory.expert_cache import CACHE_HEADER, HAND, MAX_SLOTS, REFERENCES, SLOT_COUNT

    stager = object.__new__(ColdExpertPrefillStager)
    stager.experts = 8
    stager.slot_bytes = 256
    stager._original_cold_bytes = 768
    stager._reclaim_shadow_start = 1024
    stager._reclaim_shadow_end = 1280
    stager._resident_base_ptr = 0x100000
    stager._layer_res_bases = (0,)
    # Expert 5 was trimmed to the host, expert 6 is a tail shadow, and expert 7 is a CLOCK victim.
    stager.sources = ({5: 768, 6: 1024, 7: 1280},)
    offsets_arr = (ctypes.c_int32 * 9)(0, 2, 2, 2, 2, ~2, ~6, ~8, 8)
    stager._offsets = offsets_arr

    admit_offsets = (ctypes.c_int64 * 16)()
    for e in range(5):
        admit_offsets[2 * e] = e * 256
        admit_offsets[2 * e + 1] = -1
    admit_offsets[2 * 5] = -1
    admit_offsets[2 * 5 + 1] = 768
    admit_offsets[2 * 6] = -1
    admit_offsets[2 * 6 + 1] = 1024
    admit_offsets[2 * 7] = -1
    admit_offsets[2 * 7 + 1] = 1280
    stager._admit_offsets_c = admit_offsets

    cache_stride = CACHE_HEADER + MAX_SLOTS + 2
    admit_cache = (ctypes.c_int64 * cache_stride)()
    admit_cache[SLOT_COUNT] = 2
    admit_cache[HAND] = 0
    admit_cache[CACHE_HEADER + 0] = 3
    admit_cache[CACHE_HEADER + 1] = 4
    stager._admit_cache_c = admit_cache

    d2d_calls = []
    stager._copy_d2d = lambda dst, src, nbytes, stream: (d2d_calls.append((dst, src, nbytes, stream)) or 0)
    stager.staging = (SimpleNamespace(data_ptr=lambda: 0x200000),)

    state = stager._prepare_sparse_admit(0)
    assert state is not None
    # Only genuinely cold expert 5 should be targeted (tail shadow 6 must be skipped).
    assert state["targets"] == {5: 4}

    stager._admit_chunk_experts(0, 0, [5, 6], state, SimpleNamespace(cuda_stream=99))
    assert state["admitted"] == 1
    assert d2d_calls == [(0x100000 + 3 * 256, 0x200000, 256, 99)]
    assert admit_offsets[2 * 3] == -1
    assert admit_offsets[2 * 5] == 3 * 256
    assert admit_cache[CACHE_HEADER + 0] == 5
    assert (int(admit_cache[REFERENCES]) & 1) == 1

    # Single-hit prompt experts must not evict warm (ref=1) decode slots.
    admit_cache[REFERENCES] = 0b11
    state2 = {"targets": {3: 1}, "count": 2, "hand": 0, "prompt_active": set(), "admitted": 0}
    stager._admit_chunk_experts(0, 0, [3], state2, SimpleNamespace(cuda_stream=99))
    assert state2["admitted"] == 0
    assert admit_cache[CACHE_HEADER + 0] == 5
    assert admit_cache[CACHE_HEADER + 1] == 4

    offsets_arr[8] = 10
    admit_cache[HAND] = state["hand"]
    admit_cache[REFERENCES] = 0
    state3 = stager._prepare_sparse_admit(0)
    assert state3 is not None and state3["targets"] == {7: 2}
    stager._admit_chunk_experts(0, 0, [6, 7], state3, SimpleNamespace(cuda_stream=99))
    assert state3["admitted"] == 1
    assert admit_offsets[2 * 6] == -1
    assert admit_offsets[2 * 7] == 4 * 256
    assert admit_cache[CACHE_HEADER + 1] == 7

    # Sparse admission protects every resident expert used by the prompt.
    stager.sources[0][3] = 1536
    offsets_arr[:] = (0, 0, 0, ~0, 7, 7, 8, 8, 19)
    admit_cache[HAND] = 1
    admit_cache[REFERENCES] = 0
    final = stager._prepare_sparse_admit(0)
    assert final["targets"] == {3: 7}
    stager._admit_chunk_experts(0, 0, [3], final, SimpleNamespace(cuda_stream=99))
    assert final["admitted"] == 0
    assert admit_cache[CACHE_HEADER + 0] == 5
    assert admit_cache[CACHE_HEADER + 1] == 7

def test_ple_split_plan_defers_pure_pre_projection_past_layer0():
    from flagmega.runtime.memory.host_staging import (
        ArtifactHostLookupTable,
        ArtifactHostTokenEmbedding,
        HostStagedDecodeEntry,
    )

    nodes = [
        SimpleNamespace(id="ple_rows_1", op="tir.buffer", inputs=()),
        SimpleNamespace(id="w_key", op="tir.constant", inputs=()),
        SimpleNamespace(id="ple_view", op="distributed.sharded_view", inputs=("ple_rows_1",)),
        SimpleNamespace(id="layer0_attn", op="tir.call", inputs=("tok",)),
        SimpleNamespace(id="ple_key_proj", op="tir.call", inputs=("ple_view", "w_key")),
        SimpleNamespace(id="layer0_moe", op="tir.call", inputs=("layer0_attn",)),
        SimpleNamespace(id="ple_key_view", op="tir.buffer_view", inputs=("ple_key_proj",)),
        SimpleNamespace(id="layer1_ple_norm", op="tir.call", inputs=("ple_key_view", "layer0_moe")),
    ]
    ir_module = SimpleNamespace(nodes=nodes, node_map={n.id: n for n in nodes})
    specs = [
        {"calls": ["layer0_attn"]},
        {"calls": ["ple_key_proj"]},
        {"calls": ["layer0_moe"], "fork_gather": True},
        {"calls": ["layer0_moe"], "join_gather": True},
        {"calls": ["layer1_ple_norm"]},
    ]
    entry = object.__new__(HostStagedDecodeEntry)
    entry._staging_cuda = True
    entry._expert_bank = object()
    entry.ir_module = ir_module
    entry.codegen = {"kernels": specs}
    entry._prepared = [None] * len(specs)
    entry._function = SimpleNamespace(parameters=[("ple_rows_1", None), ("token_row", None)])
    entry._staged_rows = (
        (object.__new__(ArtifactHostLookupTable), {"rows_parameter_index": 0}),
        (object.__new__(ArtifactHostTokenEmbedding), {"rows_parameter_index": 1}),
    )
    entry._compute_ple_split_index()
    assert entry._bank_graph_split_plan == ((0, 2, 3), (1, 4))
    assert entry._fast_stage_indices == (1,)
    assert entry._slow_stage_indices == (0,)

def test_reuse_screened_candidates_matches_dp4a3_refine3():
    from flagmega.codegen.triton.programs.kernel_programs import _reuse_screened_candidates

    programs = [
        {
            "symbol": "head_refine3",
            "num_warps": 8,
            "entry_events": ["e0"],
            "device_functions": [],
            "pipeline_schedule": None,
            "render_calls": [{
                "screen_phase": "refine3",
                "result": "logits",
                "local_n_capacity": 128,
                "int8_plane_screen": {
                    "candidates": "cand1",
                    "count": "cnt1",
                    "final_candidates": "cand2",
                    "final_count": "cnt2",
                },
            }],
        },
        {
            "symbol": "sample_next",
            "num_warps": 4,
            "entry_events": ["e1"],
            "device_functions": [],
            "pipeline_schedule": None,
            "render_calls": [{
                "family": "greedy_sample",
                "variant": "distributed_argmax",
                "single_owner": True,
                "batch_capacity": 1,
                "result_capacity": 1,
                "logits": "logits",
                "vocab_size": 128,
            }],
        },
    ]
    launches = [
        {
            "entry_symbol": "head_refine3",
            "call_path": [],
            "invocation_kind": "program",
            "argument_bindings": ["a"],
            "requires_grid_wide_sync": False,
            "grid": [32, 1, 1],
            "num_warps": 8,
        },
        {
            "entry_symbol": "sample_next",
            "call_path": [],
            "invocation_kind": "program",
            "argument_bindings": ["a"],
            "requires_grid_wide_sync": False,
            "grid": [1, 1, 1],
            "num_warps": 4,
        },
    ]
    _reuse_screened_candidates(programs, launches)
    assert programs[1]["num_warps"] == 1
    assert launches[1]["num_warps"] == 1
    assert programs[1]["render_calls"][0]["screened_candidates"] == "cand2"
    assert programs[1]["render_calls"][0]["screened_count"] == "cnt2"

def test_adjust_victims_for_resident_orders_coldest_first(tmp_path):
    import struct
    from flagmega.runtime.memory.source_rdata import _adjust_victims_for_resident

    # Build a v1 frequency profile for 1 layer, 6 experts: rank 0 (hottest) -> 5 (coldest):
    # expert 0 (rank 0), 1 (rank 1), 2 (rank 2), 3 (rank 3), 4 (rank 4), 5 (rank 5)
    profile = tmp_path / "exp.prof"
    pairs = [(0, e) for e in range(6)]
    raw = struct.pack("<5I", 1, 1, 6, 6, 6) + b"".join(struct.pack("<HH", l, e) for l, e in pairs)
    profile.write_bytes(raw)

    layout = SimpleNamespace(num_layers=1, num_experts=6)
    # All 6 experts resident.
    offsets = b"".join(struct.pack("<2q", e * 64, -1) for e in range(6))
    # Importer emits hottest-first dynamic tail (e.g. [2, 3, 4, 5]); runtime must
    # sort coldest-first so CLOCK hand=0 evicts expert 5 before expert 2.
    adjusted = _adjust_victims_for_resident(layout, offsets, ((2, 3, 4, 5),), 4, str(profile))
    assert adjusted == ((5, 4, 3, 2),)

def test_sm120_int8_gemv_geometry_and_q6k_row4_contract():
    from flagmega.abi.platforms.nvidia.sm120.projection import int8_gemv_task_geometry
    from flagmega.codegen.triton.catalogs.quantized.block_fp8 import Q6_K_DP4A_Q8, Q6_K_DP4A_Q8_ROW4

    # Block-32 hc8 down projection (260x8192) uses 1-row tasks (grid=260, warps=4);
    # block-128 keeps 4-row tasks (grid=65, warps=4).
    assert int8_gemv_task_geometry(1, 260, 8192, reuse_rows=True, block_k=32) == (260, 4)
    assert int8_gemv_task_geometry(1, 256, 8192, reuse_rows=True, block_k=32) == (256, 4)
    assert int8_gemv_task_geometry(1, 260, 8192, reuse_rows=True, block_k=128) == (65, 4)
    assert Q6_K_DP4A_Q8.parameters["tile_n"] == 8
    assert Q6_K_DP4A_Q8_ROW4.parameters["tile_n"] == 4

def test_sm120_router_logits_four_row_threshold():
    from flagmega.codegen.triton.implementation import _plan_fp32_router_logits
    from flagmega.ir import DType, tensor_type

    def make_req(experts):
        act = tensor_type(DType.FLOAT32, (1, 2048))
        weights = tensor_type(DType.BFLOAT16, (experts, 2048))
        result = tensor_type(DType.FLOAT32, (1, experts))
        return SimpleNamespace(
            result_type=result,
            input_types=(act, weights),
            params={"tile_k": 256, "num_warps": 4},
        )

    # in_proj_ba (64x2048) uses 1 row/CTA (grid=64) instead of 4 rows/CTA (grid=16);
    # MoE router (256x2048) uses 4 rows/CTA (grid=64).
    assert _plan_fp32_router_logits(None, make_req(64)) == ((64, 4), "router_logits")
    assert _plan_fp32_router_logits(None, make_req(256)) == ((64, 4), "router_logits")

def test_vmm_kv_growth_keeps_fixed_va_and_zero_graph_recaptures():
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    class _FakeVmmBuffer:
        def __init__(self, max_bytes, granularity=64):
            self.max_bytes = max_bytes
            self.granularity = granularity
            self.tensor = torch.zeros(max_bytes, dtype=torch.uint8)
            self._pages = []
            self.mapped_bytes = 0
            self.zero_mapped_calls = 0

        @property
        def has_borrowed_pages(self):
            return any(page_idx is not None for _, _, page_idx in self._pages)

        def pages_needed_for(self, needed_bytes):
            target = ((min(self.max_bytes, max(0, needed_bytes)) + self.granularity - 1)
                      // self.granularity * self.granularity)
            return max(0, (target - self.mapped_bytes) // self.granularity)

        def grow_to(self, needed_bytes, *, borrow_pages=None, zero_new=True):
            count = self.pages_needed_for(needed_bytes)
            if count <= 0:
                return 0
            borrowed = borrow_pages(count) if borrow_pages is not None else None
            old = self.mapped_bytes
            for i in range(count):
                off = old + i * self.granularity
                page_idx, handle = borrowed[i] if borrowed is not None else (None, 100 + len(self._pages))
                self._pages.append((off, handle, page_idx))
            self.mapped_bytes = old + count * self.granularity
            if zero_new:
                self.tensor[old:min(self.mapped_bytes, self.max_bytes)].zero_()
            return count

        def shrink_to(self, target_bytes, *, return_page=None):
            target = ((min(self.max_bytes, max(0, target_bytes)) + self.granularity - 1)
                      // self.granularity * self.granularity)
            returned = 0
            while self._pages and self._pages[-1][0] >= target:
                _, handle, page_idx = self._pages.pop()
                if page_idx is not None:
                    if return_page is not None:
                        return_page(page_idx, handle)
                    returned += 1
            self.mapped_bytes = self._pages[-1][0] + self.granularity if self._pages else 0
            return returned

        def zero_mapped(self):
            self.zero_mapped_calls += 1
            self.tensor[:min(self.mapped_bytes, self.max_bytes)].zero_()

    class _FakeTailBorrow:
        has_vmm = True

        def __init__(self):
            self.lent = []
            self.returned = []
            self.finished = 0
            self._next_page = 500

        @property
        def kv_pages_lent(self):
            return len(self.lent) - len(self.returned)

        def borrow_kv_pages(self, count):
            out = []
            for _ in range(count):
                self._next_page -= 1
                item = (self._next_page, 9000 + self._next_page)
                self.lent.append(item)
                out.append(item)
            return out

        def return_kv_page(self, page_index, handle):
            self.returned.append((page_index, handle))

        def finish_kv_return(self):
            self.finished += 1

    entry = object.__new__(HostStagedDecodeEntry)
    entry._device = "cpu"
    entry._capacity = 262144
    entry._paged_config = SimpleNamespace(block_size=256, num_blocks=1024, storage_shape=(1024, 2, 4))
    entry._index_config = SimpleNamespace(block_size=256, num_blocks=1024, storage_shape=(1024, 1, 2))
    entry._config = {"eos_token_id": 0, "ngram_size": 2}
    entry._require_loaded = lambda: None
    entry._synchronize_device = lambda _torch: None
    entry._tail_borrow = _FakeTailBorrow()
    clears = []
    entry._clear_cuda_graphs = lambda: clears.append("graph")
    entry._clear_step_graphs = lambda: clears.append("step")

    vmm_paged = _FakeVmmBuffer(1024 * 8, granularity=64)
    vmm_index = _FakeVmmBuffer(1024 * 2, granularity=64)
    vmm_paged.grow_to(24 * 8)
    vmm_index.grow_to(24 * 2)
    paged_tensor = vmm_paged.tensor.view(torch.int8).view((1024, 2, 4))
    index_tensor = vmm_index.tensor.view(torch.int8).view((1024, 1, 2))
    orig_paged_ptr = paged_tensor.data_ptr()
    orig_index_ptr = index_tensor.data_ptr()

    state = SimpleNamespace(
        length=4096,
        gdn=SimpleNamespace(convolution=torch.zeros(4), recurrent=torch.zeros(4)),
        paged=SimpleNamespace(
            config=entry._paged_config, kv_caches=paged_tensor,
            seq_lens=torch.zeros(1, dtype=torch.int32), slot_mapping=torch.zeros(1, dtype=torch.int64),
        ),
        index=SimpleNamespace(
            config=entry._index_config, kv_caches=index_tensor,
            seq_lens=torch.zeros(1, dtype=torch.int32), slot_mapping=torch.zeros(1, dtype=torch.int64),
        ),
        history=(torch.zeros(2),),
        next_history=(torch.zeros(2),),
        history_swapped=False,
        context=[0],
        staged_token=None,
        staged_token_value=None,
        vmm_paged=vmm_paged,
        vmm_index=vmm_index,
        vmm_initial_bytes=(24 * 8, 24 * 2),
        kv_mapped_tokens=0,
    )
    state.kv_mapped_tokens = entry._compute_kv_mapped_tokens(state)
    assert state.kv_mapped_tokens >= 6144

    # 4K -> 1K (5120 tokens) fits in initial mapped pages with zero borrow and zero graph clears.
    entry.ensure_kv_capacity(state, 5120)
    assert state.paged.kv_caches.shape == (1024, 2, 4)
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert clears == []
    assert entry._tail_borrow.kv_pages_lent == 0

    # Growing to 64K and then 256K borrows tail pages into the exact same fixed VA with ZERO graph clears!
    entry.ensure_kv_capacity(state, 65536)
    assert state.kv_mapped_tokens >= 65536
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert entry._tail_borrow.kv_pages_lent > 0
    assert clears == []

    entry.ensure_kv_capacity(state, 262144)
    assert state.kv_mapped_tokens == 262144
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert clears == []

    # reset_state(preserve_graphs=True) returns all borrowed pages, keeps VA fixed, and keeps graphs intact!
    entry.reset_state(state, preserve_graphs=True)
    assert entry._tail_borrow.kv_pages_lent == 0
    assert entry._tail_borrow.finished == 1
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert vmm_paged.zero_mapped_calls == 1 and vmm_index.zero_mapped_calls == 1
    assert clears == []
