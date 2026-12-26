# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary SM120 CTAs for batch-one GDN (16 Q/K heads, 48 V heads)."""

import triton
import triton.language as tl

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _ab_exchange as _ab_exchange
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _ab_gates as _ab_gates
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _batched_byte_dot as _batched_byte_dot,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _conv as _conv
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _conv_four_heads as _conv_four_heads,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _conv_sample as _conv_sample
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _conv_weights as _conv_weights
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _dp4a as _dp4a
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _gate_values as _gate_values
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _gdn_ab_gates_kernel as _gdn_ab_gates_kernel,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _gdn_conv_l2_kernel as _gdn_conv_l2_kernel,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _gdn_prep_fused_kernel as _gdn_prep_fused_kernel,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _history_offsets as _history_offsets,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _iq4_packet as _iq4_packet
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _load_gate_input as _load_gate_input,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _q8_byte as _q8_byte
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _q8_pack as _q8_pack
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _read_ab_exchange as _read_ab_exchange,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _unit_l2 as _unit_l2
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import _unpack_bytes as _unpack_bytes
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import _commit_q_history as _commit_q_history
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import (
    _gdn_commit_prefix_kernel as _gdn_commit_prefix_kernel,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import (
    _gdn_commit_prefix_prep_kernel as _gdn_commit_prefix_prep_kernel,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import (
    _gdn_rms_silu_out_kernel as _gdn_rms_silu_out_kernel,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import (
    _gdn_state_core_kernel as _gdn_state_core_kernel,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import _normalize_qk as _normalize_qk
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import (
    _recurrent_delta_step as _recurrent_delta_step,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import _rms_silu as _rms_silu
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import _rms_silu_rows as _rms_silu_rows
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import _state_head_tile as _state_head_tile
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import (
    _state_prefix_step as _state_prefix_step,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import _state_step as _state_step
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import _state_update as _state_update
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_state import (
    _state_update_rows as _state_update_rows,
)


@triton.jit
def _conv_general(history, current, weight, out, head, history_out,
                  CONV_CHANNELS: tl.constexpr, KEY_DIM: tl.constexpr, NUM_KEY_HEADS: tl.constexpr,
                  TAPS: tl.constexpr, ROWS: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
                  ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
                  QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr):
    channel = head * KEY_DIM + tl.arange(0, KEY_DIM)
    active = channel < CONV_CHANNELS
    dtype: tl.constexpr = current.dtype.element_ty
    hist = channel // 8 * (TAPS * 8) + channel % 8
    samples = ()
    weights = ()
    for tap in tl.static_range(TAPS):
        samples += (tl.load(history + hist + tap * 8, active, 0).to(tl.float32),)
    for tap in tl.static_range(TAPS + 1):
        weights += (tl.load(weight + channel * (TAPS + 1) + tap, active, 0).to(dtype).to(tl.float32),)
    first: tl.constexpr = TAPS if CURRENT_FIRST else 0
    for m in tl.static_range(ROWS):
        x = tl.load(current + m * CONV_CHANNELS + channel, active, 0).to(tl.float32)
        window = samples + (x,)
        value = window[first] * weights[first]
        if ROUND_PRODUCTS:
            value = value.to(dtype).to(tl.float32)
        for i in tl.static_range(TAPS):
            if CURRENT_FIRST:
                sample, factor = window[i], weights[i]
            else:
                sample, factor = window[i + 1], weights[i + 1]
            if ROUND_PRODUCTS:
                value += (sample * factor).to(dtype).to(tl.float32)
            else:
                value = tl.fma(sample, factor, value)
        if ROUND_BEFORE_ACTIVATION:
            value = value.to(dtype).to(tl.float32)
        value = (value * tl.sigmoid(value)).to(dtype).to(tl.float32)
        if head < 2 * NUM_KEY_HEADS:
            value = _unit_l2(value, QK_NORM_ADD, QK_NORM_EPS)
            if PRESCALE_Q:
                value = tl.where(head < NUM_KEY_HEADS, value * KEY_DIM ** -0.5, value)
        tl.store(out + m * CONV_CHANNELS + channel, value, active, eviction_policy="evict_last")
        samples = window[1:]
    history_out = history if history_out is None else history_out
    for tap in tl.static_range(TAPS):
        tl.store(history_out + hist + tap * 8, samples[tap], active)

@triton.jit
def _gdn_prep_fused_q8_kernel(
    history, current, weight, out, x, wa, wb, dt, decay, beta, gate, done,
    HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
    USE_Q8_1: tl.constexpr, A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROWS: tl.constexpr = 1, history_out=None,
    PREP_NUM_WARPS: tl.constexpr = 4, CONV_HEADS_PER_CTA: tl.constexpr = 1,
    CONV_CHANNELS: tl.constexpr = 10240, HIDDEN_K: tl.constexpr = 5120,
    NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48, KEY_DIM: tl.constexpr = 128,
    CONV_KERNEL_SIZE: tl.constexpr = 4,
):
    pid = tl.program_id(0)
    if pid < NUM_VALUE_HEADS:
        tl.store(done + pid, 0)
        _ab_gates(x, wa, wb, dt, decay, beta, gate, pid, USE_Q8_1,
                  A_IS_LOG, ROUND_PROJECTIONS, ROUND_BETA, ROWS, PREP_NUM_WARPS, True, HIDDEN_K, NUM_VALUE_HEADS)
    else:
        if CONV_CHANNELS != 10240 or KEY_DIM != 128 or NUM_KEY_HEADS != 16 or CONV_KERNEL_SIZE != 4:
            _conv_general(history, current, weight, out, pid - NUM_VALUE_HEADS, history_out,
                          CONV_CHANNELS, KEY_DIM, NUM_KEY_HEADS, CONV_KERNEL_SIZE - 1, ROWS,
                          ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
                          QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q)
        elif CONV_HEADS_PER_CTA == 4:
            tl.static_assert(PREP_NUM_WARPS == 4)
            _conv_four_heads(history, current, weight, out, (pid - NUM_VALUE_HEADS) * 4, HIST_LAYOUT, ROUND_PRODUCTS,
                             ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, QK_NORM_ADD, QK_NORM_EPS,
                             PRESCALE_Q, ROWS, history_out)
        else:
            _conv(history, current, weight, out, pid - NUM_VALUE_HEADS, PREP_NUM_WARPS, HIST_LAYOUT, ROUND_PRODUCTS,
                  ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, True, QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q,
                  ROWS, history_out=history_out, VECTOR_WEIGHTS=True)


@triton.jit
def _gdn_state_core_q8_kernel(
    conv, beta, gate, state, scratch, done, z, gamma, q8_out,
    TILE_V: tl.constexpr, NUM_WARPS: tl.constexpr, PRESCALE_Q: tl.constexpr, EPS: tl.constexpr,
    TILED_HEADS: tl.constexpr = True, ROUND_CORE: tl.constexpr = False, SIGMOID_ONLY: tl.constexpr = False,
    ROWS: tl.constexpr = 1, UNROLL_M: tl.constexpr = False, HEAD_CONTIGUOUS: tl.constexpr = False,
    state_out=None,
    NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
    KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240,
):
    head, v_tile = _state_head_tile(TILE_V, HEAD_CONTIGUOUS, NUM_VALUE_HEADS, VALUE_DIM)
    if ROWS == 1 and not HEAD_CONTIGUOUS:
        row, core = _state_update(conv, beta, gate, state, head, TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS,
                                  state_out, NUM_KEY_HEADS, NUM_VALUE_HEADS, KEY_DIM, VALUE_DIM)
        if ROUND_CORE:
            core = core.to(z.dtype.element_ty).to(tl.float32)
        tl.store(scratch + head * VALUE_DIM + row, core, cache_modifier=".cg")
    else:
        _state_update_rows(conv, beta, gate, state, scratch, head, v_tile, z.dtype.element_ty,
                           TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS, ROUND_CORE, ROWS, UNROLL_M,
                           state_out, NUM_KEY_HEADS, NUM_VALUE_HEADS, KEY_DIM, VALUE_DIM, CONV_CHANNELS)
    # Publish all rows before the last CTA acquires the release sequence.
    tl.debug_barrier()
    old_count = tl.atomic_add(done + head, 1, sem="acq_rel", scope="gpu")
    if old_count == VALUE_DIM // TILE_V - 1:
        tl.store(done + head, 0)
        _rms_silu_rows(
            scratch, z, gamma, q8_out, head, EPS, NUM_WARPS, SIGMOID_ONLY, ROWS, True, NUM_VALUE_HEADS, VALUE_DIM
        )
