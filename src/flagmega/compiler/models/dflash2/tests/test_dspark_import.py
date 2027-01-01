# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from flagmega.compiler.models.dflash2 import DFlash2Importer
from flagmega.ir import verify_module


def test_minicpm_dspark_import():
    checkpoint = Path("/mnt/home-nas/resource/ml/models/MiniCPM-o-5_5-VL-only-DSpark")
    if not (checkpoint / "model.safetensors").is_file():
        pytest.skip("MiniCPM DSpark checkpoint is unavailable")
    importer = DFlash2Importer(checkpoint)
    config = importer.config
    assert config.draft_variant == "dspark"
    assert config.sample_from_anchor
    assert config.conv_kernel_size == config.conv_group_size == 0
    assert config.sliding_window == 4096
    assert not config.is_causal
    assert config.markov_rank == 256 and config.enable_confidence_head
    commit, draft = importer.import_commit_module(), importer.import_draft_module()
    for module in (commit, draft):
        verify_module(module, expected_dialect="high_level", expected_stage="imported")
    output = draft.node_map[draft.function_map[draft.entry].outputs[0]]
    assert tuple(axis.fixed_value for axis in output.type.shape) == (15, 2048)


def test_dspark_registry_resolves_shared_qwen_model_type():
    from flagmega.compiler.core.importer.core.model import importer_registry
    from flagmega.errors import ImporterError

    identity = {"architectures": ["Qwen3DSparkModel"], "model_type": "qwen3"}
    assert importer_registry.resolve(identity, full_model=True).name == "dflash2"
    identity["model_type"] = "qwen3_5"
    with pytest.raises(ImporterError, match="ambiguous"):
        importer_registry.resolve(identity, full_model=True)


def test_nvfp4_dspark_commit_step_fuses_kv_and_preserves_outputs():
    checkpoint = Path("/mnt/home-nas/resource/ml/models/MiniCPM-o-5_5-VL-only-DSpark")
    if not (checkpoint / "model.safetensors").is_file():
        pytest.skip("MiniCPM DSpark checkpoint is unavailable")
    importer = DFlash2Importer(checkpoint, projection_quantization="nvfp4")
    module = importer.import_commit_module(fixed_tokens=importer.config.block_size)
    verify_module(module, expected_dialect="high_level", expected_stage="imported")
    outputs = module.function_map[module.entry].outputs
    assert len(outputs) == 10
    assert outputs == tuple(name for i in range(5) for name in (f"l{i}_commit_k_rope", f"l{i}_commit_v"))
    projections = [node for node in module.nodes if node.op == "math.matmul"]
    assert len(projections) == 2
    _, kv = projections
    assert tuple(axis.fixed_value for axis in kv.type.shape) == (15, 5120)
    assert sum(node.op == "tensors.slice" and node.inputs == (kv.id,) for node in module.nodes) == 10
