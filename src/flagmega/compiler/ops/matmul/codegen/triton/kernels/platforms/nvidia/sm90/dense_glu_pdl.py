# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register-pipelined paired BF16 GEMV with Hopper dependent launch."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _load_weight(pointer, rows, cols, width: tl.constexpr, layout: tl.constexpr):
    lanes = tle.gpu.set_layout(pointer + rows * width + cols, layout)
    return tl.inline_asm_elementwise(
        "{ .reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0; "
        "ld.global.L1::no_allocate.L2::128B.L2::cache_hint.v4.b32 {$0,$1,$2,$3}, [$4], policy; }",
        constraints="=r,=r,=r,=r,l,l,l,l,l,l,l,l",
        args=[lanes], dtype=tl.bfloat16, is_pure=False, pack=8,
    )


@triton.jit
def _activation_tile(pointer, columns, block, block_width: tl.constexpr, layout: tl.constexpr):
    values = tl.load(pointer + columns + block * block_width)
    return tle.gpu.set_layout(values[None, :], layout).to(tl.float32)


@triton.jit
def dense_glu_pdl(
    source, gate, up, result, WIDTH: tl.constexpr, norm_weight=None, norm_stats=None,
    STATS_COUNT: tl.constexpr = 0, EPSILON: tl.constexpr = 0.0, WEIGHT_BIAS: tl.constexpr = 0.0,
    ROW_GROUPS: tl.constexpr = 1,
):
    ROWS: tl.constexpr = 8
    TILE_K: tl.constexpr = 256
    WARPS: tl.constexpr = 8
    STEPS: tl.constexpr = WIDTH // TILE_K
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [WARPS, 1], [1, 0])
    layout_k: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    layout_n: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    column = tle.gpu.set_layout(tl.arange(0, TILE_K), layout_k)
    row = tl.program_id(0) * ROWS * ROW_GROUPS + tle.gpu.set_layout(tl.arange(0, ROWS), layout_n)
    columns = tle.gpu.set_layout(column[None, :], layout)
    rows = tle.gpu.set_layout(row[:, None], layout)

    activation_layout: tl.constexpr = tle.gpu.BlockEncoding([8], [32], [WARPS], [0])
    activation_index = tle.gpu.set_layout(tl.arange(0, WIDTH), activation_layout)
    if norm_weight is not None:
        weight = tl.load(norm_weight + activation_index, eviction_policy="evict_last").to(tl.float32)

    gate_weight = _load_weight(gate, rows, columns, WIDTH, layout)
    up_weight = _load_weight(up, rows, columns, WIDTH, layout)
    pending_gate = _load_weight(gate, rows, columns + TILE_K, WIDTH, layout)
    pending_up = _load_weight(up, rows, columns + TILE_K, WIDTH, layout)
    tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1)

    activation = tl.load(source + activation_index, eviction_policy="evict_last")
    if norm_weight is not None:
        wide = activation.to(tl.float32)
        if STATS_COUNT and STATS_COUNT <= 256:
            stats_layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [WARPS], [0])
            shard = tle.gpu.set_layout(tl.arange(0, triton.next_power_of_2(STATS_COUNT)), stats_layout)
            squares = tl.load(norm_stats + shard, shard < STATS_COUNT, 0.0, eviction_policy="evict_last")
            sum_squares = tl.sum(squares, 0)
        else:
            sum_squares = tl.sum(wide * wide, 0)
        inverse = tl.rsqrt(sum_squares / WIDTH + EPSILON)
        normalized = (wide * inverse).to(tl.bfloat16).to(tl.float32)
        scale = weight if WEIGHT_BIAS == 0.0 else (weight + WEIGHT_BIAS).to(tl.bfloat16).to(tl.float32)
        activation = (normalized * scale).to(tl.bfloat16)
    scratch = tle.gpu.alloc((WIDTH,), tl.bfloat16, nv_mma_shared_layout=False)
    shared = tle.gpu.local_ptr(scratch, (0,))
    tl.store(shared + activation_index, activation)
    tl.debug_barrier()

    for group in tl.static_range(ROW_GROUPS):
        if group > 0:
            row += ROWS
            rows = tle.gpu.set_layout(row[:, None], layout)
            gate_weight = _load_weight(gate, rows, columns, WIDTH, layout)
            up_weight = _load_weight(up, rows, columns, WIDTH, layout)
            pending_gate = _load_weight(gate, rows, columns + TILE_K, WIDTH, layout)
            pending_up = _load_weight(up, rows, columns + TILE_K, WIDTH, layout)
        value = _activation_tile(shared, column, 0, TILE_K, layout)
        gate_acc = tle.gpu.set_layout(tl.zeros((ROWS, TILE_K), tl.float32), layout)
        up_acc = tle.gpu.set_layout(tl.zeros((ROWS, TILE_K), tl.float32), layout)
        gate_acc = tl.fma(value, gate_weight.to(tl.float32), gate_acc)
        up_acc = tl.fma(value, up_weight.to(tl.float32), up_acc)
        for step in tl.range(2, STEPS - 2, loop_unroll_factor=2):
            value = _activation_tile(shared, column, step - 1, TILE_K, layout)
            next_gate = _load_weight(gate, rows, columns + step * TILE_K, WIDTH, layout)
            gate_acc = tl.fma(value, pending_gate.to(tl.float32), gate_acc)
            pending_gate = next_gate
            next_up = _load_weight(up, rows, columns + step * TILE_K, WIDTH, layout)
            up_acc = tl.fma(value, pending_up.to(tl.float32), up_acc)
            pending_up = next_up

        if group == ROW_GROUPS - 1:
            tl.inline_asm_elementwise(
                "griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
            )
        for step in tl.range(STEPS - 2, STEPS, loop_unroll_factor=2):
            value = _activation_tile(shared, column, step - 1, TILE_K, layout)
            next_gate = _load_weight(gate, rows, columns + step * TILE_K, WIDTH, layout)
            gate_acc = tl.fma(value, pending_gate.to(tl.float32), gate_acc)
            pending_gate = next_gate
            next_up = _load_weight(up, rows, columns + step * TILE_K, WIDTH, layout)
            up_acc = tl.fma(value, pending_up.to(tl.float32), up_acc)
            pending_up = next_up

        value = _activation_tile(shared, column, STEPS - 1, TILE_K, layout)
        gate_acc = tl.fma(value, pending_gate.to(tl.float32), gate_acc)
        up_acc = tl.fma(value, pending_up.to(tl.float32), up_acc)
        gate_value = tl.sum(gate_acc, 1).to(tl.bfloat16).to(tl.float32)
        up_value = tl.sum(up_acc, 1).to(tl.bfloat16).to(tl.float32)
        activated = (gate_value * tl.sigmoid(gate_value)).to(tl.bfloat16).to(tl.float32)
        tl.store(result + row, (activated * up_value).to(tl.bfloat16), eviction_policy="evict_last")
