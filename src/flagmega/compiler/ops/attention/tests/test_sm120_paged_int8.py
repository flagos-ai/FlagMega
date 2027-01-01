# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU numerical checks for SM120 grouped INT8 paged attention."""

import math
from types import SimpleNamespace

import pytest
import torch

from flagmega.compiler.core.codegen.triton.families.selection import dispatch
from flagmega.compiler.ops.attention.codegen.triton.paged import propose_gqa_decode_paged_attention
from flagmega.ir import DType, tensor_type
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


_PAGE = 256
_TILE = 64
_SCALE = 256 ** -0.5


def test_transactional_verify_admits_only_width_invariant_gqa_decode(monkeypatch):
    state = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=2, head_dim=256, block_size=256, num_blocks=1025,
        cache_dtype="uint8", kv_quant="int8_g64",
    )
    node = SimpleNamespace(inputs=("query", "state", "layer"), attrs={"layout": ("seq", "head", "dim")})
    module = SimpleNamespace(
        node_map={"state": SimpleNamespace(type=state.ref_type)},
        metadata={"speculative_state_abi": 1, BINDING_KEY: {"role": SPECULATIVE_VERIFY_ROLE}},
    )
    context = SimpleNamespace(
        target=SimpleNamespace(hardware=object()), module=module, implementations=lambda *_, **__: (),
    )

    def check_admission(_hardware, _implementations, problem, *, predicate):
        generic = SimpleNamespace(contract={"kernel_scheme": "gqa_decode_int8"})
        packed = SimpleNamespace(contract={**generic.contract, "paged_kv_quant": "int8_g64"})
        assert problem.fusion_role is None
        assert predicate(generic)
        assert not predicate(packed)
        return None, None

    monkeypatch.setattr(dispatch, "select_scheduled_implementation", check_admission)
    monkeypatch.setattr(dispatch, "implementation_matches_hardware", lambda *_, **__: True)
    query = tensor_type(DType.BFLOAT16, (16, 16, 256))
    assert propose_gqa_decode_paged_attention(node, context, query, 0, 1) is None


def _int8(values):
    peak = values.abs().amax(dim=-1, keepdim=True)
    return (values * (127 / peak.clamp_min(1e-30))).round().to(torch.int8), peak / 127


def _sample(tokens, base):
    generator = torch.Generator().manual_seed(4107 + tokens)
    count = math.ceil((base + tokens) / _PAGE)
    # Physical pages contain distinct KV rows. Use a shuffled block table, with
    # one unused physical page, to catch assumptions of physically sequential KV.
    table = torch.randperm(count + 1, generator=generator)[:-1]
    q = torch.randn((2, 4, tokens * 8, 64), generator=generator).bfloat16().float()
    shape = (count + 1, 2, 4, _PAGE, 64)
    k, ks = _int8(torch.randn(shape, generator=generator))
    # Independent scales across both KV rows and channels, stored in FP16.
    v, vs = _int8(torch.randn(shape, generator=generator) * 0.25)
    return q, k, ks.half().float(), v, vs.half().float(), table


_Q_STEP = 8


def _split_count(tokens, tiles):
    packs = math.ceil(tokens / _Q_STEP)
    return min(72 if tokens == 1 else 36 // packs, math.ceil(tiles / 4))


def _prefix_result(q, keys, ks, values, vs, table, offset, tokens, split_count):
    # Casting the signed codes to FP32 represents these INT32 dot products
    # exactly: each 64-component sum fits the exact 24-bit integer range.
    qi, qs = _int8(q)
    tile_count = math.ceil((offset + tokens) / _TILE)
    row_prefix = offset + torch.arange(tokens).repeat_interleave(8) + 1
    partials = []
    for split in range(split_count):
        peak = torch.full((2, tokens * 8, 1), -torch.inf)
        norm = torch.zeros_like(peak)
        acc = torch.zeros((2, 4, tokens * 8, 64))
        for tile in range(tile_count * split // split_count, tile_count * (split + 1) // split_count):
            begin = tile * _TILE
            page = table[begin // _PAGE]
            rows = slice(begin % _PAGE, begin % _PAGE + _TILE)
            score = ((qi.float() @ keys[page, :, :, rows].float().transpose(-1, -2))
                     * qs * ks[page, :, :, rows].transpose(-1, -2)).sum(1) * _SCALE
            if begin + _TILE > offset + 1:
                score.masked_fill_(begin + torch.arange(_TILE) >= row_prefix[:, None], -torch.inf)
            new_peak = torch.maximum(peak, score.amax(-1, keepdim=True))
            safe_peak = new_peak.masked_fill(new_peak == -torch.inf, 0)
            alpha = (peak - safe_peak).exp()
            p = (score - safe_peak).exp()
            norm = norm * alpha + p.sum(-1, keepdim=True)
            weighted = p.half().float()[:, None] * vs[page, :, :, rows].transpose(-1, -2)
            pi, ps = _int8(weighted)
            acc = acc * alpha[:, None] + (pi.float() @ values[page, :, :, rows].float()) * ps
            peak = new_peak
        partials.append((peak, norm, acc))
    peak, norm, acc = (torch.stack(items) for items in zip(*partials, strict=True))
    weights = (peak - peak.amax(0)).exp()
    return (acc * weights[:, :, None]).sum(0) / (norm * weights).sum(0)[:, None]


def _reference(q, keys, ks, values, vs, table, base, tokens):
    def logical_pages(codes, scale):
        return (codes[table].float() * scale[table]).permute(1, 2, 0, 3, 4).flatten(2, 3)[:, :, :base + tokens]

    k, v = logical_pages(keys, ks), logical_pages(values, vs)
    # Work in chunks so the test stays small at T=2048.
    out = []
    for start in range(0, tokens, 32):
        end = min(tokens, start + 32)
        score = (q[:, :, start * 8:end * 8] @ k.transpose(-1, -2)).sum(1) * _SCALE
        causal = torch.arange(base + tokens) <= base + torch.arange(start, end).repeat_interleave(8)[:, None]
        p = score.masked_fill(~causal, -torch.inf).softmax(-1)
        out.append(p[:, None] @ v)
    return torch.cat(out, dim=2)


def _check_error(output, reference):
    output = output.bfloat16().float()
    error = (output - reference).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(output.flatten().double(), reference.flatten().double(), dim=0).item()
    print(f"max_abs={error:.7f}, cosine={cosine:.7f}")
    assert error <= 5e-3
    assert cosine >= 0.9995


@pytest.mark.parametrize("tokens", [64, 512, 2048])
def test_int8_prefill_matches_dequantized_attention(tokens):
    base = 251
    q, *cache = _sample(tokens, base)
    # Eight query heads grouped with eight consecutive tokens.
    out = [_prefix_result(q[:, :, start * 8:(start + _Q_STEP) * 8], *cache, base + start, _Q_STEP, 1)
           for start in range(0, tokens, _Q_STEP)]
    _check_error(torch.cat(out, dim=2), _reference(q, *cache, base, tokens))


@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 9, 16])
def test_packed_verify_merges_causal_splits(tokens):
    base = 255
    q, *cache = _sample(tokens, base)
    out = []
    for start in range(0, tokens, _Q_STEP):
        count = min(tokens - start, _Q_STEP)
        tiles = math.ceil((base + start + count) / _TILE)
        splits = _split_count(tokens, tiles)
        out.append(_prefix_result(q[:, :, start * 8:(start + count) * 8], *cache, base + start, count, splits))
    _check_error(torch.cat(out, dim=2), _reference(q, *cache, base, tokens))


@pytest.mark.parametrize(("tokens", "active_splits"), [(1, 72), (8, 36), (16, 18)])
def test_256k_split_geometry(tokens, active_splits):
    tiles = 262144 // _TILE
    splits = _split_count(tokens, tiles)
    assert splits == active_splits
    spans = [(tiles * split // splits, tiles * (split + 1) // splits) for split in range(splits)]
    assert [tile for lo, hi in spans for tile in range(lo, hi)] == list(range(tiles))
    assert max(hi - lo for lo, hi in spans) - min(hi - lo for lo, hi in spans) <= 1
