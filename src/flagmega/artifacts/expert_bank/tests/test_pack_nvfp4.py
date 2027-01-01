# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import struct
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from flagmega.artifacts.expert_bank.assets import read_expert_bank_assets, verify_expert_bank_assets
from flagmega.artifacts.expert_bank.pack import pack_modelopt_expert_bank
from flagmega.errors import ArtifactError, IRVerificationError
from flagmega.io.checkpoint_storage import SafetensorsStorage
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank


def _checkpoint(path, layout, scale, *, compressed, layers=(0,)):
    tensors = {}
    for layer in layers:
        for expert in range(layout.num_experts):
            for part, (rows, width) in zip(("gate", "up", "down"), layout.projection_shapes, strict=True):
                prefix = f"model.layers.{layer}.mlp.experts.{expert}.{part}_proj."
                weight = "weight_packed" if compressed else "weight"
                scalar = "weight_global_scale" if compressed else "weight_scale_2"
                tensors[prefix + weight] = torch.full((rows, width // 2), layer + expert + 3, dtype=torch.uint8)
                tensors[prefix + "weight_scale"] = torch.full((rows, width // 16), 2.0).to(torch.float8_e4m3fn)
                tensors[prefix + scalar] = torch.tensor(scale, dtype=torch.float32)
    save_file(tensors, path)
    return SafetensorsStorage(path)


def _pack_image(root, bank, checkpoint, **options):
    descriptor, sections = pack_modelopt_expert_bank(root, bank, checkpoint, "model.", **options)
    verify_expert_bank_assets(
        root, descriptor, bank, {section.name: section for section in sections}, verify_images=True,
    )
    paths, _ = read_expert_bank_assets(root, descriptor, bank)
    return [paths[name].read_bytes() for name in ("resident_base", "cold_mapped_base")]


def _write_donor(source, descriptor, checkpoint):
    (source / "artifact.json").write_text(json.dumps({
        "target": "nvidia-sm120", "expert_bank": descriptor,
        "metadata": {"checkpoint_path": str(checkpoint.root), "model_prefix": "model."},
    }))


def test_reuse_nvfp4_experts_with_a_different_resident_ranking(tmp_path):
    original = nvfp4_bank(NVFP4ExpertLayout(1, 2, 1, 16, 32, 1))
    reordered = nvfp4_bank(NVFP4ExpertLayout(1, 2, 1, 16, 32, None, resident_ids=((1,),)))
    checkpoint = _checkpoint(tmp_path / "tensors.safetensors", original.nvfp4, 8.0, compressed=True)
    source = tmp_path / "source"
    descriptor, _ = pack_modelopt_expert_bank(source, original, checkpoint, "model.")
    _write_donor(source, descriptor, checkpoint)
    repacked = _pack_image(tmp_path / "repacked", reordered, checkpoint, source_artifact=source)
    assert repacked == _pack_image(tmp_path / "fresh", reordered, checkpoint)


def test_pack_nvfp4_noncontiguous_source_layers(tmp_path):
    layout = NVFP4ExpertLayout(2, 2, 1, 16, 32, 1, source_layers=(0, 2))
    bank = nvfp4_bank(layout)
    checkpoint = _checkpoint(tmp_path / "tensors.safetensors", layout, 8.0, compressed=True, layers=(0, 1, 2))
    source = tmp_path / "source"
    resident, cold = _pack_image(source, bank, checkpoint)
    assert resident[layout.slot_bytes] == 5
    assert cold[layout.slot_bytes] == 6

    descriptor, _ = pack_modelopt_expert_bank(source, bank, checkpoint, "model.")
    packed_layout = json.loads((source / descriptor["packing_manifest"]).read_text())["layout"]
    assert packed_layout["source_layers"] == [0, 2]
    assert NVFP4ExpertLayout(**packed_layout) == layout

    _write_donor(source, descriptor, checkpoint)
    contiguous = nvfp4_bank(replace(layout, source_layers=None))
    with pytest.raises(ArtifactError, match="incompatible NVFP4 layout"):
        pack_modelopt_expert_bank(tmp_path / "repacked", contiguous, checkpoint, "model.", source_artifact=source)


def test_nvfp4_identity_source_layers_keep_the_default_bank_hash():
    default = NVFP4ExpertLayout(2, 2, 1, 16, 32, 1)
    explicit = replace(default, source_layers=[0, 1])
    assert explicit.source_layers is None
    assert "source_layers" not in explicit.to_data()
    assert nvfp4_bank(explicit).manifest_sha256 == nvfp4_bank(default).manifest_sha256


@pytest.mark.parametrize("layers", [(0,), (0, 0), (2, 0), (-1, 2), (False, 2), (0, 2.0), "02"])
def test_nvfp4_rejects_invalid_source_layers(layers):
    with pytest.raises(IRVerificationError, match="source layers"):
        NVFP4ExpertLayout(2, 2, 1, 16, 32, 1, source_layers=layers)


def test_compressed_experts_pack_into_modelopt_slots(tmp_path):
    layout = NVFP4ExpertLayout(1, 2, 1, 16, 32, 1)
    bank = nvfp4_bank(layout)
    compressed = _checkpoint(tmp_path / "compressed.safetensors", layout, 8.0, compressed=True)
    modelopt = _checkpoint(tmp_path / "modelopt.safetensors", layout, 0.125, compressed=False)
    root = tmp_path / "compressed"
    packed = _pack_image(root, bank, compressed)
    assert packed == _pack_image(tmp_path / "modelopt", bank, modelopt)
    assert packed == _pack_image(root, bank, compressed)
    for expert, image in enumerate(packed):
        for (offset, _, _, _), (rows, width) in zip(layout.components, layout.projection_shapes, strict=True):
            codes_end = offset + rows * (width // 2)
            scale_end = codes_end + rows * (width // 16)
            assert image[offset:codes_end] == bytes([expert + 3]) * (codes_end - offset)
            assert image[codes_end:scale_end] == bytes([0x40]) * (scale_end - codes_end)
            assert struct.unpack_from("<f", image, scale_end) == (0.125,)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan"), 1e-40])
def test_compressed_experts_reject_invalid_global_scale(tmp_path, scale):
    layout = NVFP4ExpertLayout(1, 2, 1, 16, 32, 1)
    bank = nvfp4_bank(layout)
    checkpoint = _checkpoint(tmp_path / "compressed.safetensors", layout, scale, compressed=True)
    root = tmp_path / "artifact"
    with pytest.raises(ArtifactError, match="weight_global_scale"):
        pack_modelopt_expert_bank(root, bank, checkpoint, "model.")
    assert not (root / "assets" / "expert-bank" / bank.manifest_sha256).exists()
