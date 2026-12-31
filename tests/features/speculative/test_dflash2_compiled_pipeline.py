# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the generic DFlash2 importer, compiler, artifact, and runtime pipeline.

Uses non-Qwen dimensions (hidden=64, layers=2, block_size=4, window=16, tap_layers=(1,3,5))
and compiles to multiple non-SM120 targets (nvidia-sm90, amd-gfx1201) to prove zero model
or hardware hardcoding.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from flagmega.artifacts import verify_artifact, write_artifact
from flagmega.artifacts.speculative import add_dflash2_assets, speculative_files
from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.evaluator import CheckpointWeightResolver, TorchEvaluator
from flagmega.compiler.core.importer import import_model
from flagmega.compiler.models.dflash2 import DFlash2Config, DFlash2Importer
from flagmega.compiler.core.importer.core.checkpoint import MemoryCheckpoint, TensorInfo
from flagmega.compiler.models.dflash2 import quantize_dflash2_checkpoint_q8_0
from flagmega.ir import DType
from flagmega.serving.speculative import (
    CompiledDFlash2DrafterRuntime,
    DrafterRuntime,
    VocabShortlist,
    is_compiled_dflash2_artifact,
)
from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession


def _make_synthetic_dflash2_checkpoint(*, is_causal: bool = True, with_selector: bool = True, seed: int = 7):
    """Build a small non-Qwen DFlash2 checkpoint in memory."""
    gen = torch.Generator().manual_seed(seed)
    hidden = 64
    vocab = 128
    layers = 2
    intermediate = 128
    hq = 4
    hk = 2
    head_dim = 16
    block_size = 4
    window = 16
    tap_layers = [1, 3, 5]
    group_size = 16
    groups = hidden // group_size
    sel_rank = 16 if with_selector else 0
    sel_top_k = 4 if with_selector else 0

    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash2",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "num_hidden_layers": layers,
        "intermediate_size": intermediate,
        "num_attention_heads": hq,
        "num_key_value_heads": hk,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": window,
        "is_causal": is_causal,
        "hidden_act": "silu",
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": tap_layers,
            "mask_token_id": 0,
            "conv_kernel_size": 2,
            "conv_group_size": group_size,
            "selector_rank": sel_rank,
            "selector_top_k": sel_top_k,
        },
    }

    def rand_w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * 0.08).to(torch.bfloat16)

    values: dict[str, torch.Tensor] = {
        "fc.weight": rand_w(hidden, hidden * len(tap_layers)),
        "hidden_norm.weight": (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(torch.bfloat16),
        "norm.weight": (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(torch.bfloat16),
    }
    if with_selector:
        values["candidate_selector.hidden_projection.weight"] = rand_w(sel_rank, hidden)

    for idx in range(layers):
        p = f"layers.{idx}."
        values.update({
            f"{p}input_layernorm.weight": (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(torch.bfloat16),
            f"{p}post_attention_layernorm.weight": (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(torch.bfloat16),
            f"{p}self_attn.q_proj.weight": rand_w(hq * head_dim, hidden),
            f"{p}self_attn.k_proj.weight": rand_w(hk * head_dim, hidden),
            f"{p}self_attn.v_proj.weight": rand_w(hk * head_dim, hidden),
            f"{p}self_attn.o_proj.weight": rand_w(hidden, hq * head_dim),
            f"{p}self_attn.q_norm.weight": (1.0 + 0.1 * torch.randn(head_dim, generator=gen)).to(torch.bfloat16),
            f"{p}self_attn.k_norm.weight": (1.0 + 0.1 * torch.randn(head_dim, generator=gen)).to(torch.bfloat16),
            f"{p}mlp.gate_proj.weight": rand_w(intermediate, hidden),
            f"{p}mlp.up_proj.weight": rand_w(intermediate, hidden),
            f"{p}mlp.down_proj.weight": rand_w(hidden, intermediate),
            f"{p}attention_conv.kernel_projection.weight": rand_w(4 * groups, hidden),
            f"{p}attention_conv.base_kernel": rand_w(2, 2, hidden),
            f"{p}mlp_conv.kernel_projection.weight": rand_w(4 * groups, hidden),
            f"{p}mlp_conv.base_kernel": rand_w(2, 2, hidden),
        })

    infos = {
        key: TensorInfo(key=key, dtype=DType.BFLOAT16, shape=tuple(val.shape), source="memory")
        for key, val in values.items()
    }
    return MemoryCheckpoint(config=config, tensors=infos, values=values), values


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)).to(x.dtype) * w.to(x.dtype)


def _ref_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    head_dim = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = positions.float().unsqueeze(-1) * inv.unsqueeze(0)
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).unsqueeze(1)
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).unsqueeze(1)
    xf = x.float()
    half = head_dim // 2
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos + rotated * sin).to(x.dtype)


def _ref_dyn_conv2(
    x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, side: int, group_size: int,
) -> torch.Tensor:
    seq_len, hidden = x.shape
    groups = hidden // group_size
    dyn_view = dyn.view(seq_len, 2, 2, groups)
    a = base[side, 0].float().unsqueeze(0) + dyn_view[:, side, 0, :].repeat_interleave(group_size, dim=-1)
    b = base[side, 1].float().unsqueeze(0) + dyn_view[:, side, 1, :].repeat_interleave(group_size, dim=-1)
    xf = x.float()
    prev = torch.cat((torch.zeros(1, hidden, dtype=torch.float32), xf[:-1]), dim=0)
    return (a * xf + b * prev).to(x.dtype)


def _ref_commit(cfg: DFlash2Config, values: dict[str, torch.Tensor], taps: torch.Tensor, positions: torch.Tensor):
    hidden = _ref_rms_norm(
        F.linear(taps.float(), values["fc.weight"].float()).to(torch.bfloat16),
        values["hidden_norm.weight"],
        cfg.rms_norm_eps,
    )
    outputs = []
    for idx in range(cfg.num_hidden_layers):
        p = f"layers.{idx}."
        k = F.linear(hidden.float(), values[f"{p}self_attn.k_proj.weight"].float()).to(torch.bfloat16)
        v = F.linear(hidden.float(), values[f"{p}self_attn.v_proj.weight"].float()).to(torch.bfloat16)
        k = k.view(-1, cfg.num_key_value_heads, cfg.head_dim)
        v = v.view(-1, cfg.num_key_value_heads, cfg.head_dim)
        k = _ref_rms_norm(k, values[f"{p}self_attn.k_norm.weight"], cfg.rms_norm_eps)
        k = _ref_rope(k, positions, cfg.rope_theta)
        outputs.extend((k, v))
    return tuple(outputs)


def _ref_draft(
    cfg: DFlash2Config,
    values: dict[str, torch.Tensor],
    block_embeds: torch.Tensor,
    positions: torch.Tensor,
    prefix_ks: list[torch.Tensor],
    prefix_vs: list[torch.Tensor],
):
    residual = block_embeds
    scale = 1.0 / math.sqrt(cfg.head_dim)
    for idx in range(cfg.num_hidden_layers):
        p = f"layers.{idx}."
        attn_norm = _ref_rms_norm(residual, values[f"{p}input_layernorm.weight"], cfg.rms_norm_eps)
        attn_dyn = F.linear(attn_norm.float(), values[f"{p}attention_conv.kernel_projection.weight"].float())
        attn_in = _ref_dyn_conv2(
            attn_norm, attn_dyn, values[f"{p}attention_conv.base_kernel"], 0, cfg.conv_group_size,
        )
        q = F.linear(attn_in, values[f"{p}self_attn.q_proj.weight"])
        k = F.linear(attn_in, values[f"{p}self_attn.k_proj.weight"])
        v = F.linear(attn_in, values[f"{p}self_attn.v_proj.weight"])
        q = _ref_rope(
            _ref_rms_norm(
                q.view(-1, cfg.num_attention_heads, cfg.head_dim),
                values[f"{p}self_attn.q_norm.weight"],
                cfg.rms_norm_eps,
            ),
            positions,
            cfg.rope_theta,
        )
        k = _ref_rope(
            _ref_rms_norm(
                k.view(-1, cfg.num_key_value_heads, cfg.head_dim),
                values[f"{p}self_attn.k_norm.weight"],
                cfg.rms_norm_eps,
            ),
            positions,
            cfg.rope_theta,
        )
        v = v.view(-1, cfg.num_key_value_heads, cfg.head_dim)
        all_k = torch.cat((prefix_ks[idx], k), dim=0)
        all_v = torch.cat((prefix_vs[idx], v), dim=0)
        repeat = cfg.num_attention_heads // cfg.num_key_value_heads
        all_k_exp = all_k.repeat_interleave(repeat, dim=1).float()
        all_v_exp = all_v.repeat_interleave(repeat, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", q.float(), all_k_exp) * scale
        if cfg.is_causal:
            p_len = prefix_ks[idx].shape[0]
            q_len = q.shape[0]
            mask = torch.zeros((q_len, p_len + q_len), dtype=torch.bool)
            for qi in range(q_len):
                mask[qi, p_len + qi + 1:] = True
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        attended = torch.einsum("hqk,khd->qhd", weights, all_v_exp).to(torch.bfloat16).reshape(-1, cfg.query_size)
        o_proj = F.linear(attended, values[f"{p}self_attn.o_proj.weight"])
        attn_out = _ref_dyn_conv2(
            o_proj, attn_dyn, values[f"{p}attention_conv.base_kernel"], 1, cfg.conv_group_size,
        )
        residual = residual + attn_out

        mlp_norm = _ref_rms_norm(residual, values[f"{p}post_attention_layernorm.weight"], cfg.rms_norm_eps)
        mlp_dyn = F.linear(mlp_norm.float(), values[f"{p}mlp_conv.kernel_projection.weight"].float())
        mlp_in = _ref_dyn_conv2(
            mlp_norm, mlp_dyn, values[f"{p}mlp_conv.base_kernel"], 0, cfg.conv_group_size,
        )
        gate = F.linear(mlp_in, values[f"{p}mlp.gate_proj.weight"])
        up = F.linear(mlp_in, values[f"{p}mlp.up_proj.weight"])
        glu = F.silu(gate.float()).to(torch.bfloat16) * up
        down = F.linear(glu, values[f"{p}mlp.down_proj.weight"])
        mlp_out = _ref_dyn_conv2(
            down, mlp_dyn, values[f"{p}mlp_conv.base_kernel"], 1, cfg.conv_group_size,
        )
        residual = residual + mlp_out

    hidden = _ref_rms_norm(residual[1:], values["norm.weight"], cfg.rms_norm_eps)
    if "candidate_selector.hidden_projection.weight" in values:
        sel = F.linear(
            hidden.float(), values["candidate_selector.hidden_projection.weight"].float(),
        ).to(torch.bfloat16)
        return hidden, sel
    return (hidden,)


@pytest.mark.parametrize("is_causal", [True, False])
def test_dflash2_importer_generic_non_qwen_config_and_numerical_parity(is_causal):
    ckpt, values = _make_synthetic_dflash2_checkpoint(is_causal=is_causal, with_selector=True)
    # Registry dispatch via import_model works automatically for DFlash2DraftModel.
    dispatched = import_model(ckpt)
    assert dispatched.metadata["model_type"] == "dflash2"
    assert dispatched.metadata["dflash2_role"] == "draft"

    importer = DFlash2Importer(ckpt)
    cfg = importer.config
    commit_ir = importer.import_commit_module()
    draft_ir = importer.import_draft_module()
    ev = TorchEvaluator(CheckpointWeightResolver(ckpt))

    gen = torch.Generator().manual_seed(99)
    taps = (torch.randn((6, cfg.tap_width), generator=gen) * 0.2).to(torch.bfloat16)
    positions = torch.arange(6, dtype=torch.int32)
    kv_ir = ev.run(commit_ir, {"taps": taps, "positions": positions})
    kv_ref = _ref_commit(cfg, values, taps, positions)
    assert len(kv_ir) == 2 * cfg.num_hidden_layers
    for got, want in zip(kv_ir, kv_ref, strict=True):
        torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)

    block = (torch.randn((cfg.block_size, cfg.hidden_size), generator=gen) * 0.2).to(torch.bfloat16)
    for prefix_len in (0, 6):
        dpos = torch.arange(prefix_len, prefix_len + cfg.block_size, dtype=torch.int32)
        prefix_ks = [kv_ir[2 * i][:prefix_len] for i in range(cfg.num_hidden_layers)]
        prefix_vs = [kv_ir[2 * i + 1][:prefix_len] for i in range(cfg.num_hidden_layers)]
        ring_ks = [
            torch.zeros((cfg.sliding_window, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            for _ in range(cfg.num_hidden_layers)
        ]
        ring_vs = [
            torch.zeros((cfg.sliding_window, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            for _ in range(cfg.num_hidden_layers)
        ]
        if prefix_len > 0:
            for i in range(cfg.num_hidden_layers):
                ring_ks[i][:prefix_len].copy_(prefix_ks[i])
                ring_vs[i][:prefix_len].copy_(prefix_vs[i])
        bounds = torch.tensor([0, prefix_len], dtype=torch.int32)
        inputs = {"block_embeds": block, "positions": dpos, "prefix_bounds": bounds}
        for i in range(cfg.num_hidden_layers):
            inputs[f"prefix_k_{i}"] = ring_ks[i]
            inputs[f"prefix_v_{i}"] = ring_vs[i]
        out_ir = ev.run(draft_ir, inputs)
        out_ref = _ref_draft(cfg, values, block, dpos, prefix_ks, prefix_vs)
        assert len(out_ir) == len(out_ref) == 2
        for got, want in zip(out_ir, out_ref, strict=True):
            torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("target", ["nvidia-sm90", "amd-gfx1201"])
def test_dflash2_compiles_to_verified_artifacts_across_targets(target, tmp_path):
    ckpt, _ = _make_synthetic_dflash2_checkpoint(is_causal=True, with_selector=True)
    importer = DFlash2Importer(ckpt)
    root = tmp_path / f"dflash2-{target}"
    for role, mod in (("commit", importer.import_commit_module()), ("draft", importer.import_draft_module())):
        compiled = Compiler(CompileOptions(target=target, codegen_backend="triton")).compile(mod)
        out_dir = root / role
        write_artifact(compiled.module, out_dir, target=target, checkpoint=ckpt, emit_executable=True)
        verify_artifact(out_dir)
    assert is_compiled_dflash2_artifact(root)


def test_compiled_dflash2_drafter_and_speculative_session_end_to_end_cpu():
    ckpt, _ = _make_synthetic_dflash2_checkpoint(is_causal=True, with_selector=True)
    importer = DFlash2Importer(ckpt)
    cfg = importer.config
    commit_ir = importer.import_commit_module()
    draft_ir = importer.import_draft_module()
    ev = TorchEvaluator(CheckpointWeightResolver(ckpt))

    gen = torch.Generator().manual_seed(123)
    embed_table = (torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen) * 0.2).to(torch.bfloat16)
    head_weights = (torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen) * 0.2).to(torch.bfloat16)

    def run_commit(taps, positions):
        return ev.run(commit_ir, {"taps": taps, "positions": positions})

    def run_draft(block_embeds, positions, prefix_bounds, prefix_ks, prefix_vs):
        inputs = {"block_embeds": block_embeds, "positions": positions, "prefix_bounds": prefix_bounds}
        for i in range(cfg.num_hidden_layers):
            inputs[f"prefix_k_{i}"] = prefix_ks[i]
            inputs[f"prefix_v_{i}"] = prefix_vs[i]
        return ev.run(draft_ir, inputs)

    drafter = CompiledDFlash2DrafterRuntime.from_callables(
        cfg,
        commit_fn=run_commit,
        draft_fn=run_draft,
        embed_table_or_fn=embed_table,
        head_weights=head_weights,
        device="cpu",
        ring_abi=True,
    )
    assert isinstance(drafter, DrafterRuntime)
    assert drafter.hidden_size == 64
    assert drafter.tap_layers == (1, 3, 5)
    assert drafter.tap_width == 192
    assert drafter.window == 16
    assert drafter.block_size == 4

    # Exercise ring wrap-around (> window positions).
    long_taps = (torch.randn((20, cfg.tap_width), generator=gen) * 0.1).to(torch.bfloat16)
    drafter.commit_taps(long_taps[:10], 0)
    drafter.commit_taps(long_taps[10:], 10)
    assert drafter.min_pos == 4
    tokens, confs = drafter.draft_with_confidence(anchor=5, position=20)
    assert len(tokens) == cfg.block_size - 1 == 3
    assert len(confs) == 3
    assert all(0 <= t < cfg.vocab_size for t in tokens)
    assert all(0.0 <= c <= 1.0 for c in confs)
    drafter.reset()

    # Run a full DFlash2SpeculativeSession loop on CPU with non-Qwen geometry.
    class _SmallTarget:
        has_dflash2_verify = True
        context_capacity = 64

        def create_outputs(self):
            return torch.empty(1, cfg.vocab_size), torch.empty(1, dtype=torch.int32)

        def reset_state(self, state, *, preserve_graphs):
            del preserve_graphs
            state.length = 0

        def prefill_into(self, logits, next_token, prompt, state, *, dflash_taps_out, require_logits):
            del logits, require_logits
            assert dflash_taps_out.shape == (min(len(prompt), cfg.sliding_window), cfg.tap_width)
            state.length += len(prompt)
            next_token.fill_(7)
            dflash_taps_out.fill_(0.05)

        def read_next_token(self, token, state):
            del state
            return int(token.item())

        def verify_into(self, logits, tokens, taps, draft, state, *, on_taps):
            del logits, state
            assert len(draft) <= cfg.block_size
            assert taps.shape == (len(draft), cfg.tap_width)
            # Accept the first proposed token and replace the second with token 9.
            preds = [draft[1] if len(draft) > 1 else 9, 9, 9, 9][:len(draft)]
            tokens[:len(preds)] = torch.tensor(preds, dtype=torch.int32)
            taps.fill_(0.05)
            on_taps(None, taps)
            return tokens, taps

        def commit_verify(self, n_keep, accepted, state, *, stream):
            del accepted, stream
            state.length += n_keep

    session = DFlash2SpeculativeSession(_SmallTarget(), drafter, max_context=64)
    state = SimpleNamespace(length=0)
    result = session.generate([1, 2, 3, 4], state, gen_len=8)
    assert len(result["token_ids"]) == 8
    assert len(result["verify_window_counts"]) == cfg.block_size == 4
    assert result["rounds"] > 0


def test_dflash2_q8_0_microkernel_selection_across_targets():
    gen = torch.Generator().manual_seed(11)
    hidden, vocab, layers, inter, hq, hk, head_dim = 256, 128, 1, 256, 4, 2, 64
    block_size, window, taps, gsize, srank, topk = 8, 32, [1, 3], 16, 32, 4
    groups = hidden // gsize
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash2",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "num_hidden_layers": layers,
        "intermediate_size": inter,
        "num_attention_heads": hq,
        "num_key_value_heads": hk,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": window,
        "is_causal": True,
        "hidden_act": "silu",
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": taps,
            "mask_token_id": 0,
            "conv_kernel_size": 2,
            "conv_group_size": gsize,
            "selector_rank": srank,
            "selector_top_k": topk,
        },
    }

    def rand_w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * 0.05).to(torch.bfloat16)

    values = {
        "fc.weight": rand_w(hidden, hidden * len(taps)),
        "hidden_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "candidate_selector.hidden_projection.weight": rand_w(srank, hidden),
        "layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "layers.0.post_attention_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "layers.0.self_attn.q_proj.weight": rand_w(hq * head_dim, hidden),
        "layers.0.self_attn.k_proj.weight": rand_w(hk * head_dim, hidden),
        "layers.0.self_attn.v_proj.weight": rand_w(hk * head_dim, hidden),
        "layers.0.self_attn.o_proj.weight": rand_w(hidden, hq * head_dim),
        "layers.0.self_attn.q_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
        "layers.0.self_attn.k_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
        "layers.0.mlp.gate_proj.weight": rand_w(inter, hidden),
        "layers.0.mlp.up_proj.weight": rand_w(inter, hidden),
        "layers.0.mlp.down_proj.weight": rand_w(hidden, inter),
        "layers.0.attention_conv.kernel_projection.weight": rand_w(4 * groups, hidden),
        "layers.0.attention_conv.base_kernel": rand_w(2, 2, hidden),
        "layers.0.mlp_conv.kernel_projection.weight": rand_w(4 * groups, hidden),
        "layers.0.mlp_conv.base_kernel": rand_w(2, 2, hidden),
    }
    infos = {
        k: TensorInfo(key=k, dtype=DType.BFLOAT16, shape=tuple(v.shape), source="memory")
        for k, v in values.items()
    }
    ckpt_q8 = quantize_dflash2_checkpoint_q8_0(MemoryCheckpoint(config=config, tensors=infos, values=values))
    draft_ir = DFlash2Importer(ckpt_q8).import_draft_module()

    sm120 = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(draft_ir)
    sm120_selected = {r.candidate_id for r in sm120.module.selections}
    assert {
        "tir.dynamic_conv.sm120_fast",
        "tir.sdpa.sm120_flash",
        "tir.quantized_matmul.sm120_q8_mma",
    } <= sm120_selected

    for target in ("nvidia-sm90", "amd-gfx1201"):
        compiled = Compiler(CompileOptions(target=target, codegen_backend="triton")).compile(draft_ir)
        selected = {r.candidate_id for r in compiled.module.selections}
        assert {
            "tir.dynamic_conv.portable",
            "tir.sdpa.portable",
            "tir.quantized_matmul.portable",
        } <= selected


def test_compiled_drafter_shortlist_selector_and_multi_target_packaging(tmp_path):
    from safetensors.torch import save_file

    ckpt, _ = _make_synthetic_dflash2_checkpoint(is_causal=True, with_selector=True)
    importer = DFlash2Importer(ckpt)
    cfg = importer.config
    commit_ir = importer.import_commit_module()
    draft_ir = importer.import_draft_module()
    ev = TorchEvaluator(CheckpointWeightResolver(ckpt))

    gen = torch.Generator().manual_seed(77)
    embed_table = (torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen) * 0.2).to(torch.bfloat16)
    head_weights = (torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen) * 0.2).to(torch.bfloat16)
    pred = (torch.randn((cfg.vocab_size, cfg.selector_rank), generator=gen) * 0.1).to(torch.bfloat16)
    succ = (torch.randn((cfg.vocab_size, cfg.selector_rank), generator=gen) * 0.1).to(torch.bfloat16)
    vocab_map = VocabShortlist(range(32), vocab_size=cfg.vocab_size, context_slots=16, prompt_tail=8)

    drafter = CompiledDFlash2DrafterRuntime.from_callables(
        cfg,
        commit_fn=lambda taps, pos: ev.run(commit_ir, {"taps": taps, "positions": pos}),
        draft_fn=lambda block, pos, bounds, pks, pvs: ev.run(
            draft_ir,
            {"block_embeds": block, "positions": pos, "prefix_bounds": bounds,
             **{f"prefix_k_{i}": pk for i, pk in enumerate(pks)},
             **{f"prefix_v_{i}": pv for i, pv in enumerate(pvs)}},
        ),
        embed_table_or_fn=embed_table,
        head_weights=head_weights,
        vocab_map=vocab_map,
        selector_pred=pred,
        selector_succ=succ,
        device="cpu",
        ring_abi=True,
    )
    drafter.note_prompt([50, 51, 52])
    assert 50 in drafter.vocab.active_token_ids()
    tokens, confs = drafter.draft_with_confidence(anchor=50, position=3)
    assert len(tokens) == cfg.draft_tokens
    assert all(tok in drafter.vocab.active_token_ids() for tok in tokens)
    assert all(0.0 < c <= 1.0 for c in confs)

    # Verify target-agnostic packaging on amd-gfx1201 (no nvidia-sm120 restriction).
    compiled_dir = tmp_path / "compiled_drafter"
    for role, mod in (("commit", commit_ir), ("draft", draft_ir)):
        res = Compiler(CompileOptions(target="amd-gfx1201", codegen_backend="triton")).compile(mod)
        write_artifact(res.module, compiled_dir / role, target="amd-gfx1201", checkpoint=ckpt, emit_executable=True)
    vocab_file = compiled_dir / "draft_vocab.txt"
    vocab_file.write_text("\n".join(str(i) for i in range(32)) + "\n", encoding="utf-8")
    save_file({"predecessor_codebook": pred, "successor_codebook": succ}, str(compiled_dir / "selector_codebooks.safetensors"))
    target_ckpt = tmp_path / "target.safetensors"
    save_file({"lm_head.weight": head_weights}, str(target_ckpt))

    bundle_root = tmp_path / "serve_bundle"
    manifest = {
        "target": "amd-gfx1201",
        "codegen_backend": "triton",
        "files": {},
        "buckets": [
            {
                "role": "speculative_verify",
                "serve_ir": {
                    "metadata": {
                        "dflash_tap_layers": [2, 4, 6],
                        "dflash_head_key": "lm_head.weight",
                    }
                },
            }
        ],
    }
    add_dflash2_assets(
        bundle_root,
        manifest,
        {
            "dflash_head_key": "lm_head.weight",
            "checkpoint_path": str(target_ckpt),
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
        },
        compiled_dir,
        vocab_file,
    )
    bundled = speculative_files(manifest)
    assert "assets/speculative/commit/artifact.json" in bundled
    assert "assets/speculative/draft/artifact.json" in bundled
    assert "assets/speculative/target_head.safetensors" in bundled
    assert "assets/speculative/draft_vocab.txt" in bundled
    assert "assets/speculative/selector_codebooks.safetensors" in bundled


def test_generic_speculative_modules_have_no_cuda_or_model_hardcoding():
    repo_src = Path(__file__).resolve().parents[3] / "src" / "flagmega"
    assert not (repo_src / "runtime" / "speculative").exists(), (
        "Speculative decoding belongs under serving/speculative/, not runtime/speculative/."
    )
    root = repo_src / "serving" / "speculative"
    files = [*sorted(root.rglob("*.py")), repo_src / "runtime" / "host_staged" / "verify_transaction.py"]
    forbidden = (
        "torch.cuda",
        "cuda_async_submit",
        "nvidia-sm120",
        "248320",
        "(19, 23, 27, 31, 35)",
    )
    for path in files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden hardcoded token {token!r} found in {path.name}"
