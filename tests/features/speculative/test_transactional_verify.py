# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch

from flagmega.abi.programs.contracts import pdl_ordered_entries
from flagmega.compiler.core.codegen.triton.programs.structured_programs import enable_bounded_pdl
from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120 import verify_state as verify
from flagmega.runtime.host_staged.verify_state import VerifyTraceArena


def test_shared_expert_stream_is_excluded_from_pdl():
    ordinary = {"program_kind": "ordinary", "invocation_kind": "program"}
    launches = [
        {**ordinary, "entry_symbol": "router", "fork_shared": True},
        {**ordinary, "entry_symbol": "shared_gate", "stream_index": 2},
        {**ordinary, "entry_symbol": "shared_gate_up", "stream_index": 2},
        {**ordinary, "entry_symbol": "shared_down", "stream_index": 2},
        {**ordinary, "entry_symbol": "gather", "stream_index": 1},
        {**ordinary, "entry_symbol": "join", "join_shared": True},
    ]
    assert pdl_ordered_entries(launches) == {"router"}
    shared_calls = (
        {"family": "fp32_router_logits", "variant": "mma"},
        {"q6_verify_m8": True},
        {"q6_verify_m8": True},
    )
    shared_programs = [
        {"symbol": launch["entry_symbol"], "render_calls": [call]}
        for launch, call in zip(launches[1:4], shared_calls, strict=True)
    ]
    enable_bounded_pdl({"kernels": launches, "programs": shared_programs})
    assert all("launch_pdl" not in program and "handles_pdl" not in program for program in shared_programs)
    assert all("launch_pdl" not in launch for launch in launches[1:])


def test_native_phase_gets_pdl_while_cold_stage_excluded():
    ordinary = {"program_kind": "ordinary", "invocation_kind": "program"}
    launches = [
        {**ordinary, "entry_symbol": "native_op"},
        {**ordinary, "entry_symbol": "q6_dp4a_op"},
        {**ordinary, "entry_symbol": "compact_down_op"},
        {**ordinary, "entry_symbol": "hc_up_op"},
        {**ordinary, "entry_symbol": "cold_stage_op"},
    ]
    programs = [
        {"symbol": "native_op", "render_calls": [{"native_phase": "prep"}]},
        {"symbol": "q6_dp4a_op", "render_calls": [{"variant": "sm120_q6_k_dp4a", "native_phase": "dp4a"}]},
        {"symbol": "compact_down_op", "render_calls": [
            {"family": "routed_nvfp4_mlp", "variant": "sm120_compact_m8", "native_phase": "res_down"},
        ]},
        {"symbol": "hc_up_op", "render_calls": [{"family": "hc_up_collapse", "variant": "sm120_hc8_up_tc_m8"}]},
        {"symbol": "cold_stage_op", "render_calls": [{"native_phase": "gate_up", "cold_stage_phase": 4}]},
    ]
    enable_bounded_pdl({"kernels": launches, "programs": programs})
    assert programs[0].get("launch_pdl") is True and not programs[0].get("handles_pdl")
    assert programs[1].get("launch_pdl") is True and programs[1].get("handles_pdl") is True
    assert programs[2].get("launch_pdl") is True and programs[2].get("handles_pdl") is True
    assert programs[3].get("launch_pdl") is True and programs[3].get("handles_pdl") is True
    assert "launch_pdl" not in programs[4]
    assert "launch_pdl" not in launches[4]


def test_call_graph_wraps_pdl_for_native_phase_without_handles_pdl():
    from pathlib import Path

    tpl = Path(
        "src/flagmega/compiler/core/codegen/triton/entrypoints/call_graph.py.jinja"
    ).read_text(encoding="utf-8")
    assert 'and not (render_calls | selectattr("native_phase", "defined") | list)' not in tpl
    assert "{% set wrap_pdl = launch_pdl | default(false) and not (handles_pdl | default(false)) %}" in tpl


def test_trace_layout():
    arena = VerifyTraceArena(device="cpu")
    assert arena.gdn_conv_qkv.shape == (30, 8, 8192)
    assert arena.gdn_trace_k.shape == arena.gdn_trace_delta.shape == (30, 8, 32, 128)
    assert arena.gdn_trace_decay.shape == (30, 8, 32)
    assert arena.index_tail.shape == (10, 3, 128)
    assert arena.index_tail.dtype == torch.bfloat16
    assert arena.index_raw.shape == (10, 8, 128)
    assert arena.index_raw.dtype == torch.float32
    assert arena.ple_trace.shape == (8, 8192)
    assert arena.gdn_pending_keep.shape == (30, 32)
    assert torch.count_nonzero(arena.gdn_pending_keep) == 0
    assert arena.gdn_pending_keep.data_ptr() == arena.gdn_trace_decay.data_ptr() + arena.gdn_trace_decay.nbytes
    assert arena.tree_meta.shape == (8,)
    assert arena.tree_meta.dtype == torch.int32
    assert torch.count_nonzero(arena.tree_meta) == 0
    assert arena.buffer.nbytes == 16_101_160
    base = arena.buffer.data_ptr()
    spans = sorted(
        (view.data_ptr() - base, view.nbytes)
        for name in arena.layout
        for view in (getattr(arena, name),)
    )
    end = 0
    for offset, size in spans:
        assert end <= offset
        assert offset % 256 == 0
        end = offset + size
    assert end == arena.buffer.nbytes
    assert arena.gdn_pending_keep.stride(0) == arena.gdn_trace_decay.stride(0)
    next_start = min(offset for offset, _ in spans if offset > arena.gdn_pending_keep.data_ptr() - base)
    assert arena.tree_meta.data_ptr() == arena.gdn_pending_keep.data_ptr() + arena.gdn_trace_decay.nbytes
    assert next_start >= arena.tree_meta.data_ptr() - base + arena.tree_meta.nbytes
    with pytest.raises(ValueError, match="arena storage"):
        VerifyTraceArena(storage=arena.buffer[:-1])


@pytest.mark.gpu
@pytest.mark.parametrize("tokens,keep", [(1, 1), (8, 3), (16, 16)])
def test_ple_transaction_ring(tokens, keep):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    import triton
    import triton.language as tl

    @triton.jit
    def commit(history, trace, count):
        channel = tl.program_id(0) * 256 + tl.arange(0, 256)
        verify._commit_history(history, trace, channel, count, 9, 1, 8192, True)

    device = "cuda"
    history = torch.randn((9, 8192), device=device)
    normalized = torch.randn((tokens, 8192), device=device)
    weight = torch.randn((8192, 4), device=device)
    output = torch.empty_like(normalized)
    trace = VerifyTraceArena(device=device, tokens=16, ple_output=True, ple_ring=True)
    expected = torch.cat((history, normalized[:keep]))[-9:]
    verify._verify_ple[(tokens * 32,)](
        history, normalized, weight, output, trace.ple_output, None, None,
        False, False, False, tokens, RING_ROWS=9, num_warps=4,
    )
    commit[(32,)](history, trace.ple_trace, keep, num_warps=4)
    assert torch.equal(history, expected)


@pytest.mark.parametrize(("family", "variant", "helper"), [
    ("update_paged_attention_kv_cache", "verify_kv", "_verify_kv"),
])
def test_transactional_template_renders(family, variant, helper):
    target = KernelTemplateSpec(family, variant, "nvidia", "sm120")
    names = getattr(verify, helper).arg_names
    signature = ", ".join(name if name.islower() else f"{name}: tl.constexpr" for name in names)
    call = dict(family=family, variant=variant, symbol="transaction", signature=signature, arguments=names)
    rendered = TritonTemplateRegistry().render_kernel(target, {"render_calls": [call]})
    compile(rendered.source, rendered.template, "exec")
    assert f"{helper}({', '.join(names)})" in rendered.source


def _gdn_step(state, key, value, decay, beta):
    decayed = state * decay
    # Match the token scan's four sequential per-lane products.
    a, b, c, d = (decayed * key).unflatten(-1, (4, 4)).unbind(-1)
    delta = (value - (((a + b) + c) + d).sum(-1)) * beta
    return decayed + delta[:, None] * key, delta


@pytest.mark.parametrize("keep", range(1, 9))
def test_cpu_gdn_replay_and_both_history_shifts(keep):
    rng = torch.Generator().manual_seed(784)
    state = torch.randn((16, 16), generator=rng)
    keys = torch.randn((8, 16), generator=rng) * 0.25
    values = torch.randn((8, 16), generator=rng)
    decays = torch.rand((8,), generator=rng)
    betas = torch.rand((8,), generator=rng)

    running = state.clone()
    trace = []
    for key, value, decay, beta in zip(keys, values, decays, betas, strict=True):
        running, delta = _gdn_step(running, key, value, decay, beta)
        trace.append((key, delta, decay))
    replay = state.clone()
    for key, delta, decay in trace[:keep]:
        replay = replay * decay + delta[:, None] * key
    prefix = state.clone()
    for token in range(keep):
        prefix, _ = _gdn_step(prefix, keys[token], values[token], decays[token], betas[token])
    assert torch.equal(replay, prefix)

    for rows in (3, 9):
        old = torch.randn((rows, 256), generator=rng)
        raw = torch.randn((8, 256), generator=rng)
        shifted = old.clone()
        for row in range(rows):
            source = row + keep
            shifted[row] = shifted[source] if source < rows else raw[source - rows]
        chronological = old.clone()
        for sample in raw[:keep]:
            chronological = torch.cat((chronological[1:], sample[None, :]))
        assert torch.equal(shifted, chronological)


def _quantize_kv(x):
    x = x.reshape(-1, 64)
    scale = (x.abs().amax(dim=-1).clamp(min=1e-12) / 127.0).half()
    codes = (x / scale.float()[:, None]).round().clamp(-128, 127).to(torch.int8)
    return codes.reshape(-1).view(torch.uint8), scale.view(torch.uint8)


def _pool_key(rows):
    pooled = torch.zeros_like(rows[0], dtype=torch.float32)
    for row in rows:
        pooled += row.float()
    pooled = (pooled * 0.25).bfloat16()
    # BF16 normalization boundary and FP32 per-key quantization.
    key = pooled.float()
    key = (key * torch.rsqrt(key.square().mean() + 1e-6)).bfloat16().float()
    scale = (key.abs().max() / 127).clamp(min=1e-12)
    return (key / scale).round().to(torch.int8), scale


@pytest.mark.parametrize("base", (253, 254, 255, 256))
@pytest.mark.parametrize("keep", range(1, 9))
def test_cpu_qsa_prefix_pool_and_paging(base, keep):
    rng = torch.Generator().manual_seed(163)
    raw = torch.randn((8, 128), generator=rng)
    keys = torch.randn((8, 128), generator=rng)
    saved = torch.randn((3, 128), generator=rng).bfloat16()
    table = (1, 0)
    slots = torch.zeros((2, 256, 132), dtype=torch.uint8)
    pooled = {}

    def write_pools(n, dst):
        for group in range(base // 4, (base + n) // 4):
            group_inputs = []
            for pos in range(group * 4, group * 4 + 4):
                group_inputs.append(saved[pos % 4] if pos < base else raw[pos - base])
            dst[table[group // 64], group % 64] = _pool_key(group_inputs)

    def write_kv(n, dst):
        for offset, token in enumerate(keys[:n], base):
            page, row = divmod(offset, 256)
            q, scale = _quantize_kv(token)
            dst[table[page], row] = torch.cat((q, scale))

    write_kv(8, slots)
    write_pools(8, pooled)
    write_pools(keep, pooled)
    tail = saved.clone()
    end = base + keep
    for sub in range(end % 4):
        pos = end // 4 * 4 + sub
        if pos >= base:
            tail[sub] = raw[pos - base].bfloat16()

    expected_slots = torch.zeros_like(slots)
    write_kv(keep, expected_slots)
    for pos in range(base, end):
        page, row = divmod(pos, 256)
        assert torch.equal(slots[table[page], row], expected_slots[table[page], row])

    all_keys = list(saved[:base % 4]) + list(raw[:keep])
    full_groups, remainder = divmod(len(all_keys), 4)
    for g in range(full_groups):
        expected_q, expected_scale = _pool_key(all_keys[g * 4:g * 4 + 4])
        logical, row = divmod(base // 4 + g, 64)
        actual_q, actual_scale = pooled[table[logical], row]
        assert torch.equal(actual_q, expected_q)
        assert torch.equal(actual_scale, expected_scale)
    expected_tail = saved.clone()
    for sub in range(remainder):
        expected_tail[sub] = all_keys[full_groups * 4 + sub].bfloat16()
    assert torch.equal(tail, expected_tail)


@pytest.mark.parametrize("rotary_half,theta", [(16, 10000.0), (32, 10000000.0), (64, 123456.0)])
def test_index_inv_freq_cache_matches_double_precision(rotary_half, theta):
    device = torch.device("cpu")
    table = verify._index_inv_freq(rotary_half, theta, device)
    expected = torch.pow(theta, -torch.arange(rotary_half, dtype=torch.float64) / rotary_half).float()
    assert table is verify._index_inv_freq(rotary_half, theta, device)
    assert torch.equal(table.view(torch.int32), expected.view(torch.int32))


def test_index_inv_freq_uses_legacy_abi_on_capture_cache_miss(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert verify._index_inv_freq(8, 345678.0, device) is None
    assert (8, 345678.0, device) not in verify._INDEX_FREQS


@pytest.mark.gpu
def test_index_inv_freq_matches_libdevice_bitwise():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def compare(Table, Device, Cached, Legacy, HALF: tl.constexpr, THETA: tl.constexpr):
        d = tl.arange(0, HALF)
        exponent = -d.to(tl.float64) / HALF
        tl.store(Device + d, libdevice.pow(tl.full((), THETA, tl.float64), exponent).to(tl.float32))
        tl.store(Cached + d, verify._index_frequency(d, HALF, THETA, Table))
        tl.store(Legacy + d, verify._index_frequency(d, HALF, THETA, None))

    for half, theta in ((16, 10000.0), (32, 10000000.0), (64, 123456.0)):
        table = verify._index_inv_freq(half, theta, torch.device("cuda:0"))
        expected, cached, legacy = (torch.empty_like(table) for _ in range(3))
        compare[(1,)](table, expected, cached, legacy, half, theta)
        assert torch.equal(expected.view(torch.int32), cached.view(torch.int32))
        assert torch.equal(expected.view(torch.int32), legacy.view(torch.int32))


def test_commit_grid_and_keep_abi(monkeypatch):
    launches = []

    class Launch:
        def __getitem__(self, grid):
            def record(*args, **options):
                launches.append((grid, args[16:18], options))
            return record

    monkeypatch.setattr(verify, "_commit", Launch())
    state = torch.empty((30, 32, 128, 128), device="meta")
    conv = torch.empty((30, 8192, 3), device="meta")
    ple = torch.empty((9, 8192), device="meta")
    lengths = torch.zeros(1, dtype=torch.int32, device="meta")
    operands = (state, conv, ple, lengths, None, lengths, None, None, VerifyTraceArena(device="meta"))
    verify.verify_commit_fused_960cta(*operands, n_keep=4)
    keep_ptr = torch.empty((), device="meta", dtype=torch.int32)
    verify.verify_commit_fused_960cta(*operands, n_keep_ptr=keep_ptr)
    options = {"LAZY_GDN": False, "HAS_INDEX": True, "HAS_PLE": True, "num_warps": 8}
    assert launches[0] == ((960,), (4, False), options)
    assert launches[1][0] == (960,)
    assert launches[1][1][0] is keep_ptr
    assert launches[1][1][1] is True
    assert launches[1][2] == options
    for keep in (0, 9, 4.0):
        with pytest.raises(ValueError, match="n_keep"):
            verify.verify_commit_fused_960cta(*operands, n_keep=keep)
    with pytest.raises(ValueError, match="n_keep_ptr"):
        verify.verify_commit_fused_960cta(*operands, n_keep_ptr=torch.empty(2, device="meta"))
