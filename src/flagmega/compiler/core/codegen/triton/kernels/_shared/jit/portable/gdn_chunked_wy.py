# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton chunked-WY Tensor Core recurrence for gated delta net."""

import triton
import triton.language as tl


@triton.jit
def _invert_unit_lower_tri(A, BT: tl.constexpr):
    """Exact recursive Schur-complement inverse of (I + A) for strictly lower-triangular A."""
    idx = tl.arange(0, BT)
    row = idx[:, None]
    col = idx[None, :]
    eye = tl.where(row == col, 1.0, 0.0)
    m1 = ((row // 2) == (col // 2)) & ((row % 2) == 1) & ((col % 2) == 0)
    T = eye - tl.where(m1, A, 0.0)
    for shift in tl.static_range(1, 5):
        s = 1 << shift
        if s < BT:
            ms = ((row // (2 * s)) == (col // (2 * s))) & (((row // s) % 2) == 1) & (((col // s) % 2) == 0)
            Es = tl.where(ms, A, 0.0)
            TE = tl.dot(T, Es, input_precision="ieee")
            T = T - tl.dot(TE, T, input_precision="ieee")
    return T


@triton.jit
def gdn_chunked_wy_head(
    qkv_ptr,
    z_ptr,
    b_ptr,
    a_ptr,
    a_log_ptr,
    dt_bias_ptr,
    norm_w_ptr,
    state_in_ptr,
    state_out_ptr,
    output_ptr,
    first,
    last,
    slot,
    head,
    key_head,
    HEADS: tl.constexpr,
    KEY_HEADS: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    TILE_K: tl.constexpr,
    TILE_V: tl.constexpr,
    BT: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr,
    GATE_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    ADD_EPSILON: tl.constexpr,
    ROUND_QK: tl.constexpr,
    ROUND_BETA: tl.constexpr,
    ROUND_CORE: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
    EPSILON: tl.constexpr,
    QK_EPSILON: tl.constexpr,
):
    k = tl.arange(0, TILE_K)
    k_mask = k < DK
    rate = -tl.exp(tl.load(a_log_ptr + head).to(tl.float32))
    bias = tl.load(dt_bias_ptr + head).to(tl.float32)

    state_head_base = (slot * HEADS + head).to(tl.int64) * DV * DK
    if first == last:
        for v0 in tl.range(0, DV, TILE_V, num_stages=1):
            v = v0 + tl.arange(0, TILE_V)
            v_mask = v < DV
            s_idx = state_head_base + v[:, None].to(tl.int64) * DK + k[None, :]
            s_mask = v_mask[:, None] & k_mask[None, :]
            tl.store(state_out_ptr + s_idx, tl.load(state_in_ptr + s_idx, s_mask, other=0.0), s_mask)
        return

    t_idx = tl.arange(0, BT)
    tr = t_idx[:, None]
    tc = t_idx[None, :]
    strict_lower = tr > tc
    causal = tr >= tc
    scale: tl.constexpr = DK ** -0.5

    for c_start in tl.range(first, last, BT, num_stages=1):
        tok = c_start + t_idx
        t_mask = tok < last
        qkv_row = qkv_ptr + tok[:, None].to(tl.int64) * QKV_STRIDE
        qk_mask = t_mask[:, None] & k_mask[None, :]

        q = tl.load(qkv_row + key_head * DK + k[None, :], qk_mask, other=0.0).to(tl.float32)
        kc = tl.load(qkv_row + (KEY_HEADS + key_head) * DK + k[None, :], qk_mask, other=0.0).to(tl.float32)

        q_sq = tl.sum(q * q, axis=1)
        k_sq = tl.sum(kc * kc, axis=1)
        if ADD_EPSILON:
            q = q * tl.rsqrt(q_sq + QK_EPSILON)[:, None]
            kc = kc * tl.rsqrt(k_sq + QK_EPSILON)[:, None]
        else:
            q = q / tl.maximum(tl.sqrt(q_sq), QK_EPSILON)[:, None]
            kc = kc / tl.maximum(tl.sqrt(k_sq), QK_EPSILON)[:, None]
        if ROUND_QK:
            q = q.to(QKV_DTYPE).to(tl.float32)
            kc = kc.to(QKV_DTYPE).to(tl.float32)
        q = tl.where(t_mask[:, None], q, 0.0)
        kc = tl.where(t_mask[:, None], kc, 0.0)

        gate_idx = tok.to(tl.int64) * HEADS + head
        beta = tl.sigmoid(tl.load(b_ptr + gate_idx, t_mask, other=0.0).to(tl.float32))
        if ROUND_BETA:
            beta = beta.to(GATE_DTYPE).to(tl.float32)
        beta = tl.where(t_mask, beta, 0.0)

        decay_in = tl.load(a_ptr + gate_idx, t_mask, other=0.0).to(tl.float32) + bias
        softplus = tl.maximum(decay_in, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(decay_in)))
        g = tl.where(t_mask, rate * softplus, 0.0)
        G = tl.cumsum(g, axis=0)

        kk = tl.dot(kc, tl.trans(kc), input_precision="ieee")
        decay_diff = tl.where(causal, G[:, None] - G[None, :], -1e9)
        A = tl.where(strict_lower, beta[:, None] * tl.exp(decay_diff) * kk, 0.0)
        T = _invert_unit_lower_tri(A, BT)

        exp_G = tl.exp(G)
        W_bf16 = tl.dot(T, (beta * exp_G)[:, None] * kc, input_precision="ieee").to(tl.bfloat16)
        q_scaled_bf16 = (exp_G[:, None] * q).to(tl.bfloat16)
        qk = tl.dot(q.to(tl.bfloat16), tl.trans(kc.to(tl.bfloat16)))
        attn_bf16 = tl.where(causal, tl.exp(decay_diff) * qk, 0.0).to(tl.bfloat16)

        G_last = tl.sum(g, axis=0)
        exp_G_last = tl.exp(G_last)
        k_decay_bf16 = (tl.where(t_mask, tl.exp(G_last - G), 0.0)[:, None] * kc).to(tl.bfloat16)
        T_beta = T * beta[None, :]
        src_state = state_in_ptr if c_start == first else state_out_ptr

        sum_sq = tl.zeros((BT,), tl.float32)
        for v0 in tl.range(0, DV, TILE_V, num_stages=1):
            v = v0 + tl.arange(0, TILE_V)
            v_mask = v < DV
            v_load_mask = t_mask[:, None] & v_mask[None, :]
            s_idx = state_head_base + v[:, None].to(tl.int64) * DK + k[None, :]
            s_mask = v_mask[:, None] & k_mask[None, :]
            S_tile = tl.load(src_state + s_idx, s_mask, other=0.0).to(tl.float32)
            vc = tl.load(qkv_row + (2 * KEY_HEADS * DK + head * DV) + v[None, :], v_load_mask, other=0.0).to(tl.float32)
            U_tile = tl.dot(T_beta, vc, input_precision="ieee")
            S_bf16_t = tl.trans(S_tile.to(tl.bfloat16))
            V_new = tl.where(t_mask[:, None], U_tile - tl.dot(W_bf16, S_bf16_t), 0.0)
            readout = (tl.dot(q_scaled_bf16, S_bf16_t) + tl.dot(attn_bf16, V_new.to(tl.bfloat16))) * scale
            if ROUND_CORE:
                readout = readout.to(OUT_DTYPE).to(tl.float32)
            sum_sq += tl.sum(readout * readout, axis=1)
            S_next = S_tile * exp_G_last + tl.dot(tl.trans(V_new.to(tl.bfloat16)), k_decay_bf16)
            tl.store(state_out_ptr + s_idx, S_next, s_mask)
            out_idx = gate_idx[:, None] * DV + v[None, :]
            tl.store(output_ptr + out_idx, readout.to(OUT_DTYPE), v_load_mask)

        inv_rms = tl.rsqrt(sum_sq / DV + EPSILON)
        for v0 in tl.range(0, DV, TILE_V, num_stages=1):
            v = v0 + tl.arange(0, TILE_V)
            v_mask = v < DV
            v_load_mask = t_mask[:, None] & v_mask[None, :]
            gamma = tl.load(norm_w_ptr + v, v_mask, other=0.0).to(tl.float32)
            out_idx = gate_idx[:, None] * DV + v[None, :]
            ro = tl.load(output_ptr + out_idx, v_load_mask, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + out_idx, v_load_mask, other=0.0).to(tl.float32)
            gated = tl.sigmoid(z) if SIGMOID_GATE else (tl.sigmoid(z) * z)
            tl.store(output_ptr + out_idx, (ro * inv_rms[:, None] * gamma[None, :] * gated).to(OUT_DTYPE), v_load_mask)


@triton.jit
def gdn_transactional_verify_head(
    qkv_ptr,
    z_ptr,
    b_ptr,
    a_ptr,
    a_log_ptr,
    dt_bias_ptr,
    norm_w_ptr,
    state_in_ptr,
    trace_k_ptr,
    trace_delta_ptr,
    trace_decay_ptr,
    output_ptr,
    tokens,
    head,
    key_head,
    HEADS: tl.constexpr,
    KEY_HEADS: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    TILE_K: tl.constexpr,
    TILE_V: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr,
    GATE_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    ADD_EPSILON: tl.constexpr,
    ROUND_QK: tl.constexpr,
    ROUND_BETA: tl.constexpr,
    ROUND_CORE: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
    EPSILON: tl.constexpr,
    QK_EPSILON: tl.constexpr,
):
    """Read-only speculative GDN scan emitting rank-1 commit trace without mutating state."""
    k = tl.arange(0, TILE_K)
    k_mask = k < DK
    rate = -tl.exp(tl.load(a_log_ptr + head).to(tl.float32))
    bias = tl.load(dt_bias_ptr + head).to(tl.float32)
    scale: tl.constexpr = DK ** -0.5
    state_head_base = head.to(tl.int64) * DV * DK

    for v0 in tl.range(0, DV, TILE_V, num_stages=1):
        v = v0 + tl.arange(0, TILE_V)
        v_mask = v < DV
        s_idx = state_head_base + v[:, None].to(tl.int64) * DK + k[None, :]
        s_mask = v_mask[:, None] & k_mask[None, :]
        state_tile = tl.load(state_in_ptr + s_idx, s_mask, other=0.0).to(tl.float32)
        for token in tl.range(0, tokens):
            row = qkv_ptr + token.to(tl.int64) * QKV_STRIDE
            head_index = key_head * DK + k
            query = tl.load(row + head_index, k_mask, other=0.0).to(tl.float32)
            key = tl.load(row + KEY_HEADS * DK + head_index, k_mask, other=0.0).to(tl.float32)
            q_sq = tl.sum(query * query, axis=0)
            k_sq = tl.sum(key * key, axis=0)
            if ADD_EPSILON:
                query = query * tl.rsqrt(q_sq + QK_EPSILON)
                key = key * tl.rsqrt(k_sq + QK_EPSILON)
            else:
                query = query / tl.maximum(tl.sqrt(q_sq), QK_EPSILON)
                key = key / tl.maximum(tl.sqrt(k_sq), QK_EPSILON)
            if ROUND_QK:
                query = query.to(QKV_DTYPE).to(tl.float32)
                key = key.to(QKV_DTYPE).to(tl.float32)
            gate_idx = token.to(tl.int64) * HEADS + head
            beta = tl.sigmoid(tl.load(b_ptr + gate_idx).to(tl.float32))
            if ROUND_BETA:
                beta = beta.to(GATE_DTYPE).to(tl.float32)
            decay_in = tl.load(a_ptr + gate_idx).to(tl.float32) + bias
            softplus = tl.maximum(decay_in, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(decay_in)))
            multiplier = tl.exp(rate * softplus)
            state_tile = state_tile * multiplier
            value = tl.load(row + 2 * KEY_HEADS * DK + head * DV + v, v_mask, other=0.0).to(tl.float32)
            update = (value - tl.sum(state_tile * key[None, :], axis=1)) * beta
            state_tile = tl.fma(update[:, None], key[None, :], state_tile)
            if v0 == 0:
                tl.store(trace_k_ptr + gate_idx * DK + k, key, k_mask)
                tl.store(trace_decay_ptr + gate_idx, multiplier)
            tl.store(trace_delta_ptr + gate_idx * DV + v, update, v_mask)
            readout = tl.sum(state_tile * (query[None, :] * scale), axis=1)
            if ROUND_CORE:
                readout = readout.to(OUT_DTYPE).to(tl.float32)
            tl.store(output_ptr + gate_idx * DV + v, readout.to(OUT_DTYPE), v_mask)

    v_full = tl.arange(0, DV)
    v_full_mask = v_full < DV
    gamma = tl.load(norm_w_ptr + v_full, v_full_mask, other=0.0).to(tl.float32)
    for token in tl.range(0, tokens):
        gate_idx = token.to(tl.int64) * HEADS + head
        out_idx = gate_idx * DV + v_full
        ro = tl.load(output_ptr + out_idx, v_full_mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(ro * ro, axis=0) / DV + EPSILON)
        z = tl.load(z_ptr + out_idx, v_full_mask, other=0.0).to(tl.float32)
        gated = tl.sigmoid(z) if SIGMOID_GATE else (tl.sigmoid(z) * z)
        tl.store(output_ptr + out_idx, (ro * inv_rms * gamma * gated).to(OUT_DTYPE), v_full_mask)
