# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sequential DSpark Markov selection and confidence on the drafter device."""

from pathlib import Path

import torch

from flagmega.errors import RuntimeContractError
from flagmega.runtime.host_staged.dspark_head import resolve_packed_head_weights


def quantize_markov_rows(weight):
    """Return signed INT8 rows and one FP32 dequantization scale per row."""
    codes = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
    scales = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)
    for start in range(0, weight.shape[0], 4096):
        rows = weight[start:start + 4096].float()
        scale = rows.abs().amax(dim=1) / 127.0
        safe_scale = torch.where(scale == 0, 1.0, scale)
        codes[start:start + rows.shape[0]].copy_((rows / safe_scale[:, None]).round().clamp(-127, 127))
        scales[start:start + rows.shape[0]].copy_(scale)
    return codes, scales


class DSparkHead:
    def __init__(self, markov_w1=None, markov_w2=None, confidence_weight=None, confidence_bias=None):
        self.markov_w1 = markov_w1
        self.markov_w2 = markov_w2.float() if markov_w2 is not None else None
        self.confidence_weight = confidence_weight.float().flatten() if confidence_weight is not None else None
        self.confidence_bias = confidence_bias.float() if confidence_bias is not None else None

    @classmethod
    def load(cls, path: Path, *, hidden_size, vocab_size, markov_rank, enable_confidence_head, device,
             packed_weights=None, draft_rows=None):
        from safetensors.torch import load_file

        shapes = {}
        if markov_rank:
            shapes.update({
                "markov_head.markov_w1.weight": (vocab_size, markov_rank),
                "markov_head.markov_w2.weight": (vocab_size, markov_rank),
            })
        if enable_confidence_head:
            shapes.update({
                "confidence_head.proj.weight": (1, hidden_size + markov_rank),
                "confidence_head.proj.bias": (1,),
            })
        tensors = load_file(path)
        if set(tensors) != set(shapes) or any(
            tuple(tensors[key].shape) != shape or not tensors[key].is_floating_point()
            for key, shape in shapes.items()
        ):
            raise RuntimeContractError("DSpark head assets do not match the compiled drafter configuration.")
        if packed_weights is not None:
            from flagmega.runtime.host_staged.dspark_head import PackedDSparkHead

            rows = (tensors[f"markov_head.markov_w{i}.weight"] for i in (1, 2))
            markov = [tuple(part.to(device) for part in quantize_markov_rows(weight)) for weight in rows]
            return PackedDSparkHead(
                packed_weights, *markov, tensors["confidence_head.proj.weight"].flatten().to(device, torch.float32),
                tensors["confidence_head.proj.bias"].to(device, torch.float32), draft_rows,
            )
        weights = {key: tensor.to(device) for key, tensor in tensors.items()}
        return cls(
            markov_w1=weights.get("markov_head.markov_w1.weight"),
            markov_w2=weights.get("markov_head.markov_w2.weight"),
            confidence_weight=weights.get("confidence_head.proj.weight"),
            confidence_bias=weights.get("confidence_head.proj.bias"),
        )

    @torch.inference_mode()
    def select(self, anchor, hidden, lm_head, vocab_ids=None):
        """Return greedy full-vocabulary IDs and confidence for each draft row.

        With a shortlist, lm_head already has one row per vocabulary mapping
        entry. Unused shortlist slots carry the sentinel ID -1.
        """
        hidden = hidden.to(device=lm_head.device, dtype=torch.float32)
        logits = hidden @ lm_head.float().t()
        hidden_width = hidden.shape[1]
        conf_hidden = None
        if self.confidence_weight is not None:
            conf_hidden = hidden @ self.confidence_weight[:hidden_width] + self.confidence_bias
        markov_w2 = self.markov_w2
        if vocab_ids is not None:
            logits.masked_fill_(vocab_ids < 0, float("-inf"))
            if markov_w2 is not None:
                markov_w2 = markov_w2.index_select(0, vocab_ids.clamp_min(0))
        previous = torch.full((1,), anchor, dtype=torch.long, device=hidden.device)
        selected, confidences = [], []
        for i, row in enumerate(logits.unbind()):
            confidence = conf_hidden[i] if conf_hidden is not None else None
            if markov_w2 is not None:
                markov = self.markov_w1.index_select(0, previous).flatten().float()
                row = row + markov_w2 @ markov
                if confidence is not None:
                    confidence = confidence + torch.dot(markov, self.confidence_weight[hidden_width:])
            column = row.argmax().reshape(1)
            previous = column if vocab_ids is None else vocab_ids.index_select(0, column)
            selected.append(previous)
            if confidence is None:
                confidence = row.softmax(dim=0).index_select(0, column).reshape(())
            else:
                confidence = confidence.sigmoid()
            confidences.append(confidence)
        # Float64 carries every int32 ID exactly, so both outputs share one host transfer.
        result = torch.stack((torch.cat(selected).double(), torch.stack(confidences))).tolist()
        return [int(token) for token in result[0]], result[1]


def load_dspark_head(root, config, device, *, verify_head_weights=None):
    path = root / "dspark_head.safetensors"
    if not path.is_file():
        if config.draft_variant == "dspark" and (config.markov_rank or config.enable_confidence_head):
            raise RuntimeContractError(f"Missing DSpark head assets at {path}.")
        return None
    packed = resolve_packed_head_weights(verify_head_weights, config, device)
    return DSparkHead.load(
        path, hidden_size=config.hidden_size, vocab_size=config.vocab_size, markov_rank=config.markov_rank,
        enable_confidence_head=config.enable_confidence_head, device=device, packed_weights=packed,
        draft_rows=config.draft_tokens,
    )
