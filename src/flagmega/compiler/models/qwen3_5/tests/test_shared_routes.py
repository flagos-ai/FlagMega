# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega.compiler.core.evaluator import CheckpointWeightResolver, TorchEvaluator
from flagmega.compiler.core.importer import import_model
from flagmega.compiler.models.qwen3_5 import Qwen35MoeImporter
from flagmega.compiler.core.passes.core.shape_bucket import refine_shape_bucket
from flagmega.runtime.states import create_gdn_state
from flagmega.runtime.states import create_paged_attention_state
from flagmega.compiler.models.qwen3_5.tests.helpers import checkpoint, configuration, ragged_inputs


@pytest.mark.parametrize("phase,tokens", [("decode", 1), ("prefill", 3)])
@pytest.mark.parametrize("kind", ["linear", "attention"])
@pytest.mark.parametrize("intermediate", [8, 12])
def test_shared_expert_does_not_depend_on_routed_expert_ids(phase, tokens, kind, intermediate):
    config = configuration()
    config["text_config"]["shared_expert_intermediate_size"] = intermediate
    module = refine_shape_bucket(import_model(
        checkpoint(config), buckets=[(phase, tokens, tokens)], max_num_seqs=1,
    ))
    prefix = f"decode_{kind}"
    output = module.node_map[f"{prefix}_moe_output"]
    routed, shared = (module.node_map[n] for n in output.inputs)
    assert routed.op == "nn.moe_combine"
    assert shared.op == "math.mul"
    down = module.node_map[shared.inputs[0]]
    assert down.op == "math.matmul"
    assert module.node_map[down.inputs[1]].type.shape[1].fixed_value == intermediate
    coefficient = module.node_map[shared.inputs[1]]
    assert coefficient.op == "tensors.broadcast_to"
    assert coefficient.inputs == (f"{prefix}_shared_gate",)
    assert module.node_map[coefficient.inputs[0]].op == "math.sigmoid"
    weights = module.node_map[routed.inputs[1]]
    assert weights.inputs == (f"{prefix}_router",)


def test_shared_branch_matches_dense_reference():
    source = checkpoint(with_values=True)
    importer = Qwen35MoeImporter(source)
    module = importer.import_module()
    _, trace = TorchEvaluator(CheckpointWeightResolver(source)).run_with_trace(
        module, ragged_inputs([7], create_gdn_state(importer.gdn_config),
                              create_paged_attention_state(importer.paged_config)))
    for kind in ("linear", "attention"):
        prefix = f"decode_{kind}"
        x = trace[f"{prefix}_post_norm"]
        weights = [trace[f"{prefix}_mlp_shared_expert_{part}_proj_weight"] for part in ("gate", "up", "down")]
        gate, up = (torch.nn.functional.linear(x, weight) for weight in weights[:2])
        hidden = torch.nn.functional.silu(gate) * up
        projected = torch.nn.functional.linear(hidden, weights[2])
        expected = projected * trace[f"{prefix}_shared_gate"]
        torch.testing.assert_close(trace[f"{prefix}_shared_experts"], expected, rtol=0, atol=0)
