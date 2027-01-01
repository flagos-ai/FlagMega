# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Screen a shared DP4A3 LM head over a whole draft block and refine its shortlist."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.verify_head_dp4a3 import (
    _argmax_pair,
    _exact_head_dot,
)


@tr.jit
def screen_head(
    x, hi2, b5, scales, out, M: tl.constexpr, N: tl.constexpr, H: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    """Reuse three packed bits per weight across all draft rows in a tensor-core tile."""
    row = tl.program_id(0) * BN + tl.arange(0, BN)
    token = tl.arange(0, 16)
    lane = tl.arange(0, BK)
    scores = tl.zeros((16, BN), tl.float32)
    for start in range(H // BK):
        k = start * BK + lane
        block = row[None, :] * (H // 32) + k[:, None] // 32
        byte_shift = (k % 4) * 8
        group = k % 32 // 4
        high = tl.load(hi2 + block * 2 + group[:, None] // 4, row[None, :] < N, 0).to(tl.uint32)
        third = tl.load(b5 + block, row[None, :] < N, 0).to(tl.uint32)
        upper = (high >> (byte_shift + group % 4 * 2)[:, None]) & 3
        bit = (third >> (byte_shift + group)[:, None]) & 1
        centered = ((upper << 6) | (bit << 5)).to(tl.int8).to(tl.float32) + 15.5
        scale = tl.load(scales + block, row[None, :] < N, 0).to(tl.float32)
        a = tl.load(x + token[:, None] * H + k[None, :], token[:, None] < M, 0).to(tl.bfloat16)
        scores = tl.dot(a, (centered * scale).to(tl.bfloat16), scores)
    tl.store(out + token[:, None] * N + row[None, :], scores, (token[:, None] < M) & (row[None, :] < N))


@tr.jit
def screen_markov(w1, s1, w2, s2, coarse, anchor, output, joint, confidence_hidden, confidence_weight, confidence,
                  N: tl.constexpr, RANK: tl.constexpr, TILE: tl.constexpr, STEP: tl.constexpr):
    """Screen joint scores so a Markov-promoted token can enter the shortlist."""
    previous = tl.load(anchor) if STEP == 0 else tl.load(output + STEP - 1)
    lane = tl.arange(0, RANK // 4)
    token = tl.program_id(0) * TILE + tl.arange(0, TILE)
    m = tl.load(w1 + previous * (RANK // 4) + lane)
    w = tl.load(w2 + token[:, None] * (RANK // 4) + lane[None, :], token[:, None] < N, 0)
    product = dp4a(w, tl.broadcast_to(m[None, :], (TILE, RANK // 4)), tl.zeros((TILE, RANK // 4), tl.int32))
    scaled = tl.sum(product, 1).to(tl.float32) * tl.load(s1 + previous)
    bonus = scaled * tl.load(s2 + token, token < N, 0)
    base = tl.load(coarse + STEP * N + token, token < N, 0)
    tl.store(joint + token, base + bonus, token < N)
    if tl.program_id(0) == 0:
        feature = tl.arange(0, RANK)
        packed = tl.load(w1 + previous * (RANK // 4) + feature // 4)
        values = (packed >> (feature % 4 * 8)).to(tl.int8).to(tl.float32)
        dot = tl.sum(values * tl.load(confidence_weight + feature), 0) * tl.load(s1 + previous)
        logit = tl.load(confidence_hidden + STEP) + dot
        tl.store(confidence + STEP, 1.0 / (1.0 + tl.exp(-logit)))


@tr.jit
def refine_head(
    x, hi2, b5, b4, mid2, lo2, scales, ids, logits, N: tl.constexpr, H: tl.constexpr, STEP: tl.constexpr,
    draft_vocab_ids=None, full_ids=None, joint_conf=None, SHORT_N: tl.constexpr = 0, THRESHOLD: tl.constexpr = 0.0,
    CANDIDATES: tl.constexpr = 0,
):
    """Evaluate exact FP32 Q8_0 dots for the selected token IDs."""
    if (tl.load(joint_conf) < THRESHOLD if SHORT_N > 0 and STEP > 0 else False):
        return
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    lanes = gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(1, layout))
    offset = tl.program_id(0) * 4 + lanes
    valid = offset < CANDIDATES if SHORT_N > 0 else tl.full((4,), True, tl.int1)
    row = tl.load(ids + offset, valid, SHORT_N).to(tl.int32)
    if SHORT_N > 0:
        row = tl.load(draft_vocab_ids + row, row < SHORT_N, N)
        tl.store(full_ids + offset, row, valid)
    score = _exact_head_dot(
        x + STEP * H, hi2, b5, b4, mid2, lo2, scales, row, (row >= 0) & (row < N), H, layout,
        x.dtype.element_ty == tl.float32,
    )
    tl.store(logits + offset, tl.where(row < N, score, -float("inf")), valid)


@tr.jit
def pick_markov(ids, exact, joint, coarse, output, N: tl.constexpr, K: tl.constexpr, STEP: tl.constexpr):
    """Use token ID as the tie-breaker so shortlist ordering cannot change ties."""
    column = tl.arange(0, K)
    token = tl.load(ids + column).to(tl.int32)
    markov = tl.load(joint + token) - tl.load(coarse + STEP * N + token)
    value = tl.load(exact + column) + markov
    _, winner = tl.reduce((value, token), 0, _argmax_pair)
    tl.store(output + STEP, winner)


@tr.jit
def pack_shortlist_weights(
    vocab_ids, hi2, b5, b4, mid2, lo2, scales, weight, weight_scale,
    H: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, PACKED_I4: tl.constexpr = False,
):
    """Decode signed Q8_0 and quantize each shortlist row for the coarse screen."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(vocab_ids + rows, rows < N, 0)
    k = tl.arange(0, H)
    block = token[:, None] * (H // 32) + k[None, :] // 32
    byte_shift = (k % 4) * 8
    group = k % 32 // 4
    pair_offset = block * 2 + group[None, :] // 4
    pair_shift = (byte_shift + group % 4 * 2)[None, :]
    bit_shift = (byte_shift + group)[None, :]
    high = (tl.load(hi2 + pair_offset).to(tl.uint32) >> pair_shift) & 3
    third = (tl.load(b5 + block).to(tl.uint32) >> bit_shift) & 1
    fourth = (tl.load(b4 + block).to(tl.uint32) >> bit_shift) & 1
    middle = (tl.load(mid2 + pair_offset).to(tl.uint32) >> pair_shift) & 3
    low = (tl.load(lo2 + pair_offset).to(tl.uint32) >> pair_shift) & 3
    q8 = ((high << 6) | (third << 5) | (fourth << 4) | (middle << 2) | low).to(tl.int8)
    value = q8.to(tl.float32) * tl.load(scales + block).to(tl.float32)
    peak = tl.max(tl.abs(value), 1)
    bound: tl.constexpr = 7.0 if PACKED_I4 else 448.0
    scale = tl.maximum(peak * (1.0 / bound), 1e-12)
    encoded = tl.clamp(value / scale[:, None], -bound, bound)
    if PACKED_I4:
        lo, hi = tl.split(libdevice.rint(tl.reshape(encoded, (BLOCK, H // 2, 2))).to(tl.int8).to(tl.uint8))
        packed = (lo & 15) | (hi << 4)
        tl.store(weight + rows[:, None] * (H // 2) + tl.arange(0, H // 2)[None, :],
                 packed, rows[:, None] < N)
    else:
        tl.store(weight + rows[:, None] * H + k[None, :], encoded, rows[:, None] < N)
    tl.store(weight_scale + rows, scale, rows < N)


@tr.jit
def prep_shortlist_hidden(x, conf_weight, bias, codes, scale, confidence, H: tl.constexpr):
    step = tl.program_id(0)
    k = tl.arange(0, H)
    value = tl.load(x + step * H + k).to(tl.float32)
    is_integer: tl.constexpr = codes.dtype.element_ty == tl.int8
    bound: tl.constexpr = 127.0 if is_integer else 448.0
    d = tl.maximum(tl.max(tl.abs(value), 0) * (1.0 / bound), 1e-12)
    normalized = tl.clamp(value / d, -bound, bound)
    tl.store(codes + step * H + k, libdevice.rint(normalized) if is_integer else normalized)
    tl.store(scale + step, d)
    tl.store(confidence + step, tl.sum(value * tl.load(conf_weight + k), 0) + tl.load(bias))


@tr.jit
def screen_head_shortlist_fp8(
    x, x_scale, weight, weight_scale, coarse,
    M: tl.constexpr, N: tl.constexpr, H: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Score the draft block with one FP8 GEMM before its dependent Markov walk."""
    token = tl.program_id(0) * BN + tl.arange(0, BN)
    step = tl.arange(0, 16)
    lane = tl.arange(0, BK)
    scores = tl.zeros((16, BN), tl.float32)
    x_bytes = x.to(tl.pointer_type(tl.uint8))
    weight_bytes = weight.to(tl.pointer_type(tl.uint8))
    for start in range(H // BK):
        k = start * BK + lane
        a = tl.load(x_bytes + step[:, None] * H + k[None, :], step[:, None] < M, 0)
        b = tl.load(weight_bytes + token[:, None] * H + k[None, :], token[:, None] < N, 0)
        scores = tl.dot(a.to(tl.float8e4nv, bitcast=True), tl.trans(b.to(tl.float8e4nv, bitcast=True)), scores)
    xs = tl.load(x_scale + step, step < M, 0)
    ws = tl.load(weight_scale + token, token < N, 0)
    tl.store(coarse + step[:, None] * N + token[None, :], scores * xs[:, None] * ws[None, :],
             (step[:, None] < M) & (token[None, :] < N))


@tr.jit
def screen_head_shortlist_i4(
    x, x_scale, weight, weight_scale, coarse,
    M: tl.constexpr, N: tl.constexpr, H: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Stream packed shortlist rows and expand them in registers for INT8 MMA."""
    token = tl.program_id(0) * BN + tl.arange(0, BN)
    step = tl.arange(0, 16)
    lane = tl.arange(0, BK // 8)
    k = tl.arange(0, BK)
    scores = tl.zeros((16, BN), tl.int32)
    words = weight.to(tl.pointer_type(tl.uint32))
    for start in range(H // BK):
        a = tl.load(x + step[:, None] * H + (start * BK + k)[None, :], step[:, None] < M, 0)
        offset = token[:, None] * (H // 8) + (start * (BK // 8) + lane)[None, :]
        word = tl.inline_asm_elementwise(
            "{ .reg .pred live; setp.ne.u32 live, $2, 0; "
            "mov.u32 $0, 0; @live ld.global.cs.u32 $0, [$1]; }",
            "=r,l,r", [words + offset, (token[:, None] < N).to(tl.int32)],
            dtype=tl.uint32, is_pure=True, pack=1,
        )
        half = tl.interleave(word.to(tl.uint16), (word >> 16).to(tl.uint16))
        packed = tl.interleave(half.to(tl.uint8), (half >> 8).to(tl.uint8))
        lo = (packed << 4).to(tl.int8) >> 4
        hi = packed.to(tl.int8) >> 4
        scores = tl.dot(a, tl.trans(tl.interleave(lo, hi)), scores, out_dtype=tl.int32)
    xs = tl.load(x_scale + step, step < M, 0)
    ws = tl.load(weight_scale + token, token < N, 0)
    tl.store(coarse + step[:, None] * N + token[None, :], scores.to(tl.float32) * xs[:, None] * ws[None, :],
             (step[:, None] < M) & (token[None, :] < N))


@tr.jit
def _merge_top2(av, ai, ab, av2, ai2, ab2, bv, bi, bb, bv2, bi2, bb2):
    best, first = _argmax_pair(av, ai, bv, bi)
    take_a = first == ai
    left_v = tl.where(take_a, av2, av)
    left_i = tl.where(take_a, ai2, ai)
    left_b = tl.where(take_a, ab2, ab)
    right_v = tl.where(take_a, bv, bv2)
    right_i = tl.where(take_a, bi, bi2)
    right_b = tl.where(take_a, bb, bb2)
    second, index = _argmax_pair(left_v, left_i, right_v, right_i)
    return best, first, tl.where(take_a, ab, bb), second, index, tl.where(index == left_i, left_b, right_b)


@tr.jit
def screen_markov_top2_early_exit(
    w1, s1, w2, s2, coarse, anchor, output, cand_short_ids, cand_bonus,
    confidence_hidden, confidence_weight, confidence, joint_conf,
    N: tl.constexpr, RANK: tl.constexpr, TILE: tl.constexpr, STEP: tl.constexpr, THRESHOLD: tl.constexpr,
    cand_score=None, branch_ids=None, branch_probs=None,
    BRANCH_STEP: tl.constexpr = -1, BRANCH_RANK: tl.constexpr = 1, branch_confidence=None,
):
    """Reduce each CTA to its two best joint scores and their Markov bonuses."""
    if BRANCH_STEP >= 0:
        if not _expand_branch(branch_ids, branch_probs, BRANCH_STEP, BRANCH_RANK):
            return
        previous = tl.load(branch_ids + BRANCH_STEP * 4 + BRANCH_RANK)
    else:
        if STEP > 0 and tl.load(joint_conf) < THRESHOLD:
            return
        previous = tl.load(anchor) if STEP == 0 else tl.load(output + STEP - 1)
    pid = tl.program_id(0)
    token = pid * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, RANK // 4)
    m = tl.load(w1 + previous * (RANK // 4) + lane)
    w = tl.load(w2 + token[:, None] * (RANK // 4) + lane[None, :], token[:, None] < N, 0)
    product = dp4a(w, tl.broadcast_to(m[None, :], (TILE, RANK // 4)),
                   tl.zeros((TILE, RANK // 4), tl.int32))
    dot = tl.sum(product, 1)
    s = tl.load(s1 + previous)
    bonus = dot.to(tl.float32) * s * tl.load(s2 + token, token < N, 0)
    base = tl.load(coarse + STEP * N + token, token < N, 0)
    missing = tl.full((TILE,), N, tl.int32)
    absent = tl.full((TILE,), -float("inf"), tl.float32)
    zeros = tl.full((TILE,), 0.0, tl.float32)
    joint = tl.where(token < N, base + bonus, absent)
    first_score, first, first_bonus, second_score, second, second_bonus = tl.reduce(
        (joint, tl.minimum(token, N), bonus, absent, missing, zeros), 0, _merge_top2,
    )
    tl.store(cand_short_ids + 2 * pid, first)
    tl.store(cand_short_ids + 2 * pid + 1, second)
    tl.store(cand_bonus + 2 * pid, first_bonus)
    tl.store(cand_bonus + 2 * pid + 1, second_bonus)
    if cand_score is not None:
        tl.store(cand_score + 2 * pid, first_score)
        tl.store(cand_score + 2 * pid + 1, second_score)
    if pid == 0:
        feature = tl.arange(0, RANK)
        packed = tl.load(w1 + previous * (RANK // 4) + feature // 4)
        values = (packed >> (feature % 4 * 8)).to(tl.int8).to(tl.float32)
        confidence_dot = tl.sum(values * tl.load(confidence_weight + feature), 0) * s
        logit = tl.load(confidence_hidden + STEP) + confidence_dot
        destination = confidence + STEP if BRANCH_STEP < 0 else branch_confidence
        tl.store(destination, 1.0 / (1.0 + tl.exp(-logit)))


@tr.jit
def pick_shortlist_markov(ids, exact, cand_bonus, output, confidence, joint_conf,
                          K: tl.constexpr, STEP: tl.constexpr, THRESHOLD: tl.constexpr):
    if (tl.load(joint_conf) < THRESHOLD if STEP > 0 else False):
        tl.store(output + STEP, tl.load(output + tl.maximum(STEP - 1, 0)))
        tl.store(confidence + STEP, 0.0)
        return
    column = tl.arange(0, tr.next_power_of_2(K))
    token = tl.load(ids + column, column < K, 2147483647).to(tl.int32)
    value = tl.load(exact + column, column < K, -float("inf")) + tl.load(cand_bonus + column, column < K, 0.0)
    _, winner = tl.reduce((value, token), 0, _argmax_pair)
    tl.store(output + STEP, winner)
    current = tl.load(confidence + STEP)
    joint = 1.0 if STEP == 0 else tl.load(joint_conf)
    tl.store(joint_conf, joint * current)


@tr.jit
def _expand_branch(ids, probs, STEP: tl.constexpr, RANK: tl.constexpr):
    return (tl.load(ids + STEP * 4 + RANK) >= 0) & (tl.load(probs + STEP * 4 + RANK) >= 0.14)

@tr.jit
def _ordered_score(score):
    bits = tl.where(score == 0.0, 0.0, score).to(tl.uint32, bitcast=True)
    return tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)


@tr.jit
def refine_and_pick_top32_markov(
    x, hi2, b5, b4, mid2, lo2, scales, short_vocab, cand_ids, cand_bonus, cand_score,
    output, confidence, joint_conf, top4_ids, top4_probs,
    N: tl.constexpr, H: tl.constexpr, SHORT_N: tl.constexpr, CANDIDATES: tl.constexpr,
    STEP: tl.constexpr, THRESHOLD: tl.constexpr, WARPS: tl.constexpr = 8,
    branch_output=None, BRANCH_STEP: tl.constexpr = -1, BRANCH_RANK: tl.constexpr = 1,
    RETURN_TOP4: tl.constexpr = True, branch_confidence=None,
):
    """Rank tile survivors and refine the best 32 in one CTA."""
    if BRANCH_STEP >= 0:
        if not _expand_branch(top4_ids, top4_probs, BRANCH_STEP, BRANCH_RANK):
            tl.store(branch_output, -1)
            tl.store(branch_output + 1, 0)
            return
    elif STEP > 0 and tl.load(joint_conf) < THRESHOLD:
        tl.store(output + STEP, tl.load(output + STEP - 1))
        tl.store(confidence + STEP, 0.0)
        if RETURN_TOP4:
            rank = tl.arange(0, 4)
            tl.store(top4_ids + STEP * 4 + rank, -1)
            tl.store(top4_probs + STEP * 4 + rank, 0.0)
        return

    pos = tl.arange(0, tr.next_power_of_2(max(32, CANDIDATES)))
    scores = tl.load(cand_score + pos, pos < CANDIDATES, -float("inf"))
    short_id = tl.load(cand_ids + pos, pos < CANDIDATES, SHORT_N)
    full_id = tl.load(short_vocab + short_id, short_id < SHORT_N, N)
    # Encode the tile survivor index in the low word and prefer smaller token IDs.
    key = (_ordered_score(scores).to(tl.uint64) << 32) | (
        ((N - full_id).to(tl.uint64) << 10) | pos.to(tl.uint64)
    )
    picked = (tl.topk(key, 32) & 1023).to(tl.int32)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    picked = gpu.set_layout(picked, gpu.SlicedEncoding(1, layout))
    short_id = tl.load(cand_ids + picked, picked < CANDIDATES, SHORT_N)
    token = tl.load(short_vocab + short_id, short_id < SHORT_N, N)
    exact = _exact_head_dot(
        x + STEP * H, hi2, b5, b4, mid2, lo2, scales, token, token < N, H, layout, x.dtype.element_ty == tl.float32,
    )
    bonus = tl.load(cand_bonus + picked, picked < CANDIDATES, 0.0)
    value = tl.where(token < N, exact + bonus, -float("inf"))
    best, winner = tl.reduce((value, token), 0, _argmax_pair)
    if BRANCH_STEP >= 0:
        tl.store(branch_output, winner)
        tl.store(branch_output + 1, tl.load(branch_confidence).to(tl.int32, bitcast=True))
    else:
        tl.store(output + STEP, winner)
        current = tl.load(confidence + STEP)
        joint = 1.0 if STEP == 0 else tl.load(joint_conf)
        tl.store(joint_conf, joint * current)
        if RETURN_TOP4:
            refined = (_ordered_score(value).to(tl.uint64) << 32) | (N - token).to(tl.uint64)
            top = tl.topk(refined, 4)
            top_id = N - top.to(tl.uint32).to(tl.int32)
            ordered = (top >> 32).to(tl.uint32)
            top_value = tl.where(ordered & 0x80000000 != 0, ordered ^ 0x80000000, ~ordered)
            weight = tl.exp(top_value.to(tl.float32, bitcast=True) - best)
            # Calibrate sibling probabilities from their odds to the confidence head.
            normalizer = tl.maximum(tl.sum(tl.exp(value - best), 0), 1.0)
            probability = tl.where(top_id < N, weight * tl.minimum(current, 1.0 / normalizer), 0.0)
            rank = tl.arange(0, 4)
            tl.store(top4_ids + STEP * 4 + rank, tl.where(top_id < N, top_id, -1))
            tl.store(top4_probs + STEP * 4 + rank, probability)



@tr.jit
def gather_commit_taps(
    taps, control, commit_taps, commit_positions, bounds, positions, anchor,
    TAP_WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr, COMMIT: tl.constexpr, TILE: tl.constexpr,
):
    """Stage both position inputs and gather the accepted rows into commit_step."""
    pid = tl.program_id(0)
    if pid == 0:
        offsets = tl.arange(0, tr.next_power_of_2(BLOCK_SIZE))
        tl.store(positions + offsets, tl.load(control + 4) + offsets, offsets < BLOCK_SIZE)
        tl.store(bounds, tl.load(control + 2))
        tl.store(bounds + 1, tl.load(control + 3))
        tl.store(anchor, tl.load(control + 5))
        if COMMIT:
            tl.store(commit_positions + offsets, tl.load(control) + offsets, offsets < BLOCK_SIZE)
    if COMMIT:
        keep = tl.load(control + 1)
        if pid * TILE < keep * TAP_WIDTH:
            offset = pid * TILE + tl.arange(0, TILE)
            row, feature = offset // TAP_WIDTH, offset % TAP_WIDTH
            active = row < keep
            slot = tl.load(control + 6 + row, active, 0)
            values = tl.load(taps + slot * TAP_WIDTH + feature, active, 0)
            tl.store(commit_taps + offset, values, active)


@tr.jit
def commit_ring_scatter(
    control, sources, k_ring, v_ring,
    WINDOW: tl.constexpr, ROW_WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr, TILE: tl.constexpr,
):
    """Publish only the accepted projection rows, including ring wraparound."""
    pid = tl.program_id(0)
    output = k_ring if pid % 2 == 0 else v_ring
    output += (pid // 2) * WINDOW * ROW_WIDTH
    source = tl.load(sources + pid).to(tl.pointer_type(tl.bfloat16))
    position, keep = tl.load(control), tl.load(control + 1)
    for start in tl.range(0, keep * ROW_WIDTH, TILE):
        offset = start + tl.arange(0, TILE)
        row, feature = offset // ROW_WIDTH, offset % ROW_WIDTH
        active = (row < keep) & (row < BLOCK_SIZE)
        values = tl.load(source + offset, active, 0)
        tl.store(output + ((position + row) % WINDOW) * ROW_WIDTH + feature, values, active)
