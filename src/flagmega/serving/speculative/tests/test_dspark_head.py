# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession


@pytest.mark.parametrize("cap", [None, 16])
def test_dspark_session_allocates_anchor_and_draft_rows(monkeypatch, cap):
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    if cap is None:
        monkeypatch.delenv("FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH", raising=False)
    else:
        monkeypatch.setenv("FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH", str(cap))
    target = SimpleNamespace(
        has_dflash2_verify=True, supports_adaptive_verify=True,
        create_outputs=lambda: (torch.empty(1, 16), torch.empty(1, dtype=torch.int32)),
    )
    drafter = SimpleNamespace(block_size=15, sample_from_anchor=True, tap_width=10)
    session = DFlash2SpeculativeSession(target, drafter)
    width = 10 if cap is None else cap
    assert session.verified.shape == (width,)
    assert session.taps.shape == (width, 10)


@pytest.mark.parametrize("single_tensor", [False, True])
def test_compiled_dspark_draft_loads_exported_head(tmp_path, monkeypatch, single_tensor):
    from flagmega import runtime
    from flagmega.compiler.models.dflash2 import save_dspark_head_assets
    from flagmega.serving.speculative.compiled_drafter import CompiledDFlash2DrafterRuntime
    from flagmega.serving.speculative.drafter_config import CompiledDrafterConfig

    hidden_size, vocab_size, rank = 4, 20, 2
    weights = {
        "markov_head.markov_w1.weight": torch.zeros(vocab_size, rank, dtype=torch.bfloat16),
        "markov_head.markov_w2.weight": torch.zeros(vocab_size, rank, dtype=torch.bfloat16),
        "confidence_head.proj.weight": torch.zeros(1, hidden_size + rank, dtype=torch.bfloat16),
        "confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
    }
    cfg = CompiledDrafterConfig(
        hidden_size, vocab_size, 1, 1, 4, 16, 15, (0,),
        draft_variant="dspark", sample_from_anchor=True, markov_rank=rank, enable_confidence_head=True,
    )
    importer = SimpleNamespace(
        config=cfg, model_prefix="", checkpoint=SimpleNamespace(keys=weights.keys(), load_tensor=weights.__getitem__),
    )
    assert save_dspark_head_assets(importer, tmp_path).is_file()
    for role in ("commit", "draft"):
        (tmp_path / role).mkdir()
        (tmp_path / role / "artifact.json").write_text("{}")

    def run_draft(*args):
        out = args[0] if single_tensor else args[-1]
        assert out.shape == (15, 4)
        out.fill_(1)

    from dataclasses import asdict

    shared = SimpleNamespace(metadata={"dflash2_config": asdict(cfg), "dflash2_ring_abi": True})
    program = SimpleNamespace(ir_module=shared, prepared=False, run_into=run_draft)
    if single_tensor:
        program.result_kind = "tensor"

    def prepare(*args, output=None):
        assert len(args) == (5 if single_tensor else 6)
        assert (output is not None) == single_tensor
        program.prepared = True

    program.prepare = prepare
    monkeypatch.setattr(runtime, "load", lambda path, device: program)
    lm = torch.arange(vocab_size, dtype=torch.float32)[:, None].expand(-1, hidden_size)
    embeddings = torch.zeros(vocab_size, hidden_size, dtype=torch.bfloat16)
    drafter = CompiledDFlash2DrafterRuntime.load(tmp_path, embeddings, lm)
    draft, confidences = drafter.draft_with_confidence(0, 0)
    assert draft == [vocab_size - 1] * 15
    assert confidences == [0.5] * 15


def test_minicpm_dspark_full_vocab_coarse_int8_accuracy():
    """Compare approximate selection on actual 5-layer draft states and vocabulary weights."""
    import json

    from flagmega.compiler.core.evaluator import CheckpointWeightResolver, TorchEvaluator
    from flagmega.compiler.models.dflash2 import DFlash2Importer
    from flagmega.compiler.models.minicpm_o.config import HEAD_KEY, MODEL_PREFIX
    from flagmega.compiler.ops.tensor.evaluate import quantize_int8_blocks
    from flagmega.serving.speculative.dspark_head import quantize_markov_rows

    models = Path("/mnt/home-nas/resource/ml/models")
    target = models / "MiniCPM-o-5.5-NVFP4"
    draft = models / "MiniCPM-o-5_5-VL-only-DSpark"
    if not (target / "model.safetensors.index.json").is_file() or not (draft / "model.safetensors").is_file():
        pytest.skip("Real MiniCPM target or DSpark checkpoint is unavailable")

    with torch.inference_mode():
        importer = DFlash2Importer(draft)
        cfg = importer.config
        evaluator = TorchEvaluator(CheckpointWeightResolver(importer.checkpoint))
        module = importer.import_draft_module()
        index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
        embed_key = MODEL_PREFIX + "embed_tokens.weight"
        anchors = (248045, 198, 11, 510, 4230, 23910, 74585, 149801)
        ring = torch.zeros((cfg.sliding_window, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        inputs = {"positions": torch.arange(cfg.block_size, dtype=torch.int32),
                  "prefix_bounds": torch.zeros(2, dtype=torch.int32)}
        for part in ("k", "v"):
            for layer in range(cfg.num_hidden_layers):
                inputs[f"prefix_{part}_{layer}"] = ring
        blocks = []
        with safe_open(target / index[embed_key], framework="pt") as source:
            table = source.get_slice(embed_key)
            mask = table[cfg.mask_token_id:cfg.mask_token_id + 1].expand(cfg.block_size - 1, -1)
            for anchor in anchors:
                inputs["block_embeds"] = torch.cat((table[anchor:anchor + 1], mask))
                hidden, = evaluator.run(module, inputs)
                blocks.append(hidden)
        hidden = torch.cat(blocks).float()

        base = torch.empty((len(hidden), cfg.vocab_size), dtype=torch.float32)
        coarse, exact = torch.empty_like(base), torch.empty_like(base)
        with safe_open(target / index[HEAD_KEY], framework="pt") as source:
            table = source.get_slice(HEAD_KEY)
            for start in range(0, cfg.vocab_size, 4096):
                stop = min(start + 4096, cfg.vocab_size)
                dense = table[start:stop].float()
                base[:, start:stop] = hidden @ dense.t()
                codes, scales = quantize_int8_blocks(dense.reshape(stop - start, -1, 32), torch.float16, "ggml_q8_0")
                exact[:, start:stop] = hidden @ (codes.float() * scales.float()).flatten(1).t()
                high = ((codes.int() >> 5).float() * 32 + 15.5) * scales.float()
                coarse[:, start:stop] = hidden @ high.bfloat16().float().flatten(1).t()

        with safe_open(draft / "model.safetensors", framework="pt") as source:
            w1, w2 = (source.get_tensor(f"markov_head.markov_w{i}.weight") for i in (1, 2))
            weight = source.get_tensor("confidence_head.proj.weight").flatten().float()
            bias = source.get_tensor("confidence_head.proj.bias").float()
        code1, scale1 = quantize_markov_rows(w1)
        code2, scale2 = quantize_markov_rows(w2)
        half = cfg.hidden_size
        conf_hidden = hidden @ weight[:half] + bias
        conf_markov = weight[half:]
        w2_float = w2.float()
        w2_codes_float = code2.float()

        def walk(k=None, reference=None):
            ids, confidence = [], []
            for start, anchor in zip(range(0, len(hidden), cfg.block_size), anchors, strict=True):
                for i in range(start, start + cfg.block_size):
                    if reference is not None and i > start:
                        anchor = int(reference[i - 1])
                    if k is None:
                        markov = w1[anchor].float()
                        prediction_confidence = (conf_hidden[i] + markov.dot(conf_markov)).sigmoid()
                        anchor = int((base[i] + w2_float.mv(markov)).argmax())
                    else:
                        markov = code1[anchor].float() * scale1[anchor]
                        prediction_confidence = (conf_hidden[i] + markov.dot(conf_markov)).sigmoid()
                        bonus = w2_codes_float.mv(code1[anchor].float()) * scale1[anchor] * scale2
                        token_ids = (coarse[i] + bonus).topk(k, sorted=False).indices
                        scores = exact[i, token_ids] + bonus[token_ids]
                        anchor = int(token_ids[scores == scores.max()].min())
                    ids.append(anchor)
                    confidence.append(prediction_confidence)
            return torch.tensor(ids), torch.stack(confidence)

        expected_ids, expected_confidence = walk()
        for k in (256, 512):
            ids, confidence = walk(k, reference=expected_ids)
            matched = int((ids == expected_ids).sum())
            confidence_error = (confidence - expected_confidence).abs().max().item()
            print(f"MiniCPM-o real CPU drafter states, K={k}: teacher-forced {matched}/{len(ids)}, "
                  f"max confidence error {confidence_error:.6g}")
            if k == 512:
                assert matched / len(ids) >= 0.98
                assert confidence_error <= 5e-3
                free_ids, free_confidence = walk(k)
                print(f"Closed-loop {int((free_ids == expected_ids).sum())}/{len(ids)}, max confidence error "
                      f"{(free_confidence - expected_confidence).abs().max().item():.6g}")
