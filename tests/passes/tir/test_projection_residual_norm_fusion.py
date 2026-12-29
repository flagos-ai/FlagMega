# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

from flagmega.compiler import Compiler
from flagmega.compiler.core.importer import MemoryCheckpoint, TensorInfo
from flagmega.compiler.models.qwen3 import import_qwen3_model
from flagmega.ir import DType
from flagmega.compiler.core.options import CompileOptions
from flagmega import ir as fm
from flagmega.compiler.core.passes.tir import find_projection_residual_norm_matches


def _checkpoint(num_layers: int) -> MemoryCheckpoint:
    hidden, intermediate, vocab = 2048, 6144, 4096
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": vocab,
        "num_hidden_layers": num_layers,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": True,
        "pad_token_id": None,
    }
    shapes = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.norm.weight": (hidden, ),
    }
    for layer in range(num_layers):
        prefix = f"model.layers.{layer}."
        shapes.update({
            prefix + "input_layernorm.weight": (hidden, ),
            prefix + "self_attn.q_proj.weight": (hidden, hidden),
            prefix + "self_attn.k_proj.weight": (1024, hidden),
            prefix + "self_attn.v_proj.weight": (1024, hidden),
            prefix + "self_attn.q_norm.weight": (128, ),
            prefix + "self_attn.k_norm.weight": (128, ),
            prefix + "self_attn.o_proj.weight": (hidden, hidden),
            prefix + "post_attention_layernorm.weight": (hidden, ),
            prefix + "mlp.gate_proj.weight": (intermediate, hidden),
            prefix + "mlp.up_proj.weight": (intermediate, hidden),
            prefix + "mlp.down_proj.weight": (hidden, intermediate),
        })
    infos = {name: TensorInfo(name, DType.BFLOAT16, shape, "metadata.safetensors") for name, shape in shapes.items()}
    return MemoryCheckpoint(config, infos)


@lru_cache(maxsize=1)
def _tir_candidates():
    return Compiler(CompileOptions(shape_bucket_segment=0)).compile(
        import_qwen3_model(_checkpoint(2)),
        stop_after="fuse-regions",
    ).module


def test_final_lm_head_has_no_residual_norm_fusion_candidate():
    module = _tir_candidates()
    point, = (point for point in module.selection_points if point.owner == "lm_head" and any(
        candidate.parameters.get("family") == "dense_matmul" for candidate in point.candidates))

    assert all(candidate.parameters.get("epilogue") != "residual_norm_stats" for candidate in point.candidates)
    selected = next(candidate for candidate in point.candidates
                    if candidate.id == module.selection_map[point.id].candidate_id)
    assert selected.parameters["family"] == "dense_matmul"
    lm_head_type = module.node_map[point.owner].type
    assert isinstance(lm_head_type, fm.DistributedType)
    assert isinstance(lm_head_type.axis_policies[-1], fm.SBPSplit)
    assert lm_head_type.partial is None
    assert "tir.next_token" in {value.id for value in module.selection_points}
