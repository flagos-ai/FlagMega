# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""DSpark head parity and device-specific dispatch."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from flagmega.serving.speculative.dspark_head import DSparkHead


def _reference(anchor, hidden, lm, w1, w2, confidence_weight, bias, ids):
    expected_ids, expected_confidence = [], []
    for hidden_row in hidden.float():
        markov = w1[anchor].float()
        score = lm.float().mv(hidden_row) + w2.float().mv(markov)
        anchor = ids[score.argmax()].item()
        confidence = (torch.cat((hidden_row, markov)) @ confidence_weight.flatten().float() + bias.float()).sigmoid()
        expected_ids.append(anchor)
        expected_confidence.append(confidence.item())
    return expected_ids, expected_confidence


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("shortlist", [False, True])
def test_dspark_head_random_parity(device, shortlist):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = torch.Generator().manual_seed(624)
    hidden = torch.randn(15, 32, generator=rng)
    lm = torch.randn(128, 32, generator=rng)
    w1 = torch.randn(128, 16, generator=rng)
    w2 = torch.randn(128, 16, generator=rng)
    conf = torch.randn(1, 48, generator=rng)
    bias = torch.randn(1, generator=rng)
    anchor = 2
    ids = torch.tensor([91, 40, 7, 37, 23]) if shortlist else torch.arange(128)
    expected_ids, expected_conf = _reference(anchor, hidden, lm[ids], w1, w2[ids], conf, bias, ids)
    head = DSparkHead(*(value.to(device) for value in (w1, w2, conf, bias)))
    if shortlist:
        mapping = torch.cat((ids, torch.tensor([-1]))).to(device=device, dtype=torch.int32)
        active_lm = torch.cat((lm[ids], torch.full((1, lm.shape[1]), 1000.0))).to(device)
    else:
        mapping = None
        active_lm = lm.to(device)
    actual_ids, actual_conf = head.select(anchor, hidden.to(device), active_lm, mapping)
    assert actual_ids == expected_ids
    assert actual_conf == pytest.approx(expected_conf, abs=1e-4)


def test_minicpm_dspark_head_real_weights():
    checkpoint = Path("/mnt/home-nas/resource/ml/models/MiniCPM-o-5_5-VL-only-DSpark/model.safetensors")
    if not checkpoint.is_file():
        pytest.skip("MiniCPM DSpark checkpoint is unavailable")
    rng = torch.Generator().manual_seed(453)
    hidden = torch.randn(15, 2048, generator=rng).bfloat16()
    ids = torch.arange(2000, 2100)
    lm = torch.randn(ids.numel(), 2048, generator=rng).bfloat16()
    with safe_open(checkpoint, framework="pt") as file:
        w1 = file.get_tensor("markov_head.markov_w1.weight")
        w2 = file.get_tensor("markov_head.markov_w2.weight")
        conf = file.get_tensor("confidence_head.proj.weight")
        bias = file.get_tensor("confidence_head.proj.bias")
        expected_ids, expected_conf = _reference(248045, hidden, lm, w1, w2[ids], conf, bias, ids)
        actual_ids, actual_conf = DSparkHead(w1, w2, conf, bias).select(248045, hidden, lm, ids)
    assert actual_ids == expected_ids
    assert actual_conf == pytest.approx(expected_conf, abs=1e-4)


@pytest.mark.gpu
def test_sm120_packed_dspark_head_replays_with_new_anchor():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires NVIDIA SM120")

    from flagmega.compiler.ops.tensor.evaluate import evaluate_pack_int8_weight
    from flagmega.runtime.host_staged.dspark_head import PackedDSparkHead
    from flagmega.serving.speculative.dspark_head import quantize_markov_rows

    vocab, width, rank, rows = 1024, 1024, 256, 15
    hidden = torch.zeros(rows, width)
    lm = torch.zeros(vocab, width)
    columns = (torch.arange(rows) * 47 + 23) % width
    hidden[torch.arange(rows), columns] = 1
    lm[2 * torch.arange(rows), columns] = 12
    lm[2 * torch.arange(rows) + 1, columns] = 12
    w1, w2 = torch.zeros(vocab, rank), torch.zeros(vocab, rank)
    w1[:, 0], w2[1::2, 0], w2[::2, 0] = 1, 1, -1
    w1[-1, 0] = -1
    confidence = torch.full((width + rank,), 0.01)
    bias = torch.zeros(1)
    node = SimpleNamespace(
        attrs={"block_k": 32, "rounding": "ggml_q8_0", "scale_dtype": "float16", "bit_planes": "dp4a_3_3_2"},
    )
    packed = evaluate_pack_int8_weight(None, node, (lm,), SimpleNamespace(torch=torch))
    markov = [tuple(part.cuda() for part in quantize_markov_rows(weight)) for weight in (w1, w2)]
    gpu = PackedDSparkHead(tuple(t.cuda() for t in packed), *markov, confidence.cuda(), bias.cuda(), rows)
    fp32 = DSparkHead(w1, w2, confidence, bias)
    for anchor in (vocab - 2, vocab - 1):
        ids, conf = gpu.select(anchor, hidden.cuda())
        expected_ids, expected_conf = fp32.select(anchor, hidden, lm)
        assert ids == expected_ids
        assert conf == pytest.approx(expected_conf, abs=1e-4)


def test_dspark_load_defaults_to_resident_packed_head(tmp_path, monkeypatch):
    from flagmega.serving.speculative.dspark_head import load_dspark_head

    (tmp_path / "dspark_head.safetensors").touch()
    device = torch.device("cuda:0")
    config = SimpleNamespace(draft_variant="dspark", enable_confidence_head=True, hidden_size=2048,
                             vocab_size=32768, markov_rank=256, draft_tokens=15)
    codes = SimpleNamespace(device=device, dtype=torch.uint8, shape=(config.vocab_size, config.hidden_size),
                            is_contiguous=lambda: True)
    scales = SimpleNamespace(device=device, dtype=torch.float16, shape=(config.vocab_size, config.hidden_size // 32),
                             is_contiguous=lambda: True)
    packed = codes, scales
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(DSparkHead, "load", lambda *_, **kwargs: kwargs)
    loaded = load_dspark_head(tmp_path, config, device, verify_head_weights=lambda: packed)
    assert loaded["packed_weights"] is packed
    assert loaded["draft_rows"] == 15
