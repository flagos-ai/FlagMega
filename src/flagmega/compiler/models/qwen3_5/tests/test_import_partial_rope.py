# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler.core.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3
from flagmega.ir.serde.print_weights import WeightPrintAnalysis
from flagmega.compiler.models.qwen3_5.tests.helpers import checkpoint


@pytest.mark.parametrize("profile", ["default", VLLM_AE10_INDUCTOR_LEVEL3])
def test_import_uses_native_partial_rope_and_keeps_full_head_norm(profile, tmp_path):
    from flagmega.compiler.models.qwen3_5 import Qwen35MoeImporter
    from flagmega.compiler.core.importer.core.model import apply_numerical_profile, importer_registry

    source = checkpoint()
    _spec = importer_registry.resolve(source.config, full_model=False)
    importer = Qwen35MoeImporter(source, layer=1, block_size=2, num_blocks=2, fused_qkvg_projection=True)
    module = apply_numerical_profile(importer.import_module(), profile)
    expected_projections = {"query", "key", "value", "gate"}
    for part in expected_projections:
        project_slice = module.node_map[f"decode_attention_{part}_slice"]
        assert project_slice.op == "tensors.slice"
        assert project_slice.inputs == ("decode_attention_qkvg",)
    for role in ("q", "k"):
        rope = module.node_map[f"decode_attention_{role}_rope"]
        assert rope.op == "tensors.concat"
        prefix, tail = (module.node_map[value] for value in rope.inputs)
        assert rope.type.shape[-1].fixed_value == 8
        assert prefix.type.shape[-1].fixed_value == tail.type.shape[-1].fixed_value == 4
        while tail.op == "tensors.cast":
            tail = module.node_map[tail.inputs[0]]
        assert tail.op == "tensors.slice" and tail.attrs["starts"] == (4,)
        norm = module.node_map[tail.inputs[0]]
        if norm.op == "tensors.cast":
            norm = module.node_map[norm.inputs[0]]
        assert norm.op == "nn.rms_norm" and norm.type.shape[-1].fixed_value == 8
    weights = WeightPrintAnalysis.analyze(module)
    assert any(node.op == "tensors.concat" and node.id in weights.values for node in module.nodes)
    assert fm.load_module(fm.emit_module(module, tmp_path / "imported.py")).semantic_hash == module.semantic_hash
