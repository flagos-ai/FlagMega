# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Export DSpark head weights alongside compiled commit and draft programs."""

from pathlib import Path

from flagmega.errors import ImporterError


def save_dspark_head_assets(importer, artifact_dir: str | Path) -> Path:
    """Write the checkpoint's Markov and confidence parameters for serving."""
    from safetensors.torch import save_file

    config = importer.config
    if config.draft_variant != "dspark":
        raise ImporterError("DSpark head export requires a DSpark checkpoint.")
    shapes = {}
    if config.markov_rank:
        shapes.update({
            "markov_head.markov_w1.weight": (config.vocab_size, config.markov_rank),
            "markov_head.markov_w2.weight": (config.vocab_size, config.markov_rank),
        })
    if config.enable_confidence_head:
        shapes.update({
            "confidence_head.proj.weight": (1, config.hidden_size + config.markov_rank),
            "confidence_head.proj.bias": (1,),
        })
    tensors = {}
    for key, shape in shapes.items():
        source_key = importer.model_prefix + key
        if source_key not in importer.checkpoint.keys:
            source_key = key
        value = importer.checkpoint.load_tensor(source_key)
        if tuple(value.shape) != shape or not value.is_floating_point():
            raise ImporterError(f"DSpark head weight {source_key!r} requires a floating tensor of shape {shape}.")
        tensors[key] = value.contiguous()
    output = Path(artifact_dir) / "dspark_head.safetensors"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, output)
    return output
