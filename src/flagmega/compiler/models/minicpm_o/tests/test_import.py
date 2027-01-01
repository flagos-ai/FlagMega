# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file

from flagmega.compiler.core.importer.core.model import import_model, import_model_layer
from flagmega.errors import ImporterError
from flagmega.ir import DType, verify_module
from flagmega.ir.schemas.shape_bucket import shape_bucket_specs
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type


def model_config():
    return {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "hidden_size": 256,
        "vocab_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "max_position_embeddings": 262144,
        "eos_token_id": 2,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": {"group": {"weights": {
                "type": "float", "num_bits": 4, "group_size": 16, "strategy": "tensor_group",
                "dynamic": False, "symmetric": True,
            }}},
        },
    }


def test_minicpmo_dispatch_reports_invalid_quantization(tmp_path):
    config = model_config()
    config["quantization_config"]["format"] = "int-quantized"
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file({"weight": torch.zeros(1)}, tmp_path / "model.safetensors")
    with pytest.raises(ImporterError, match="nvfp4-pack-quantized"):
        import_model(tmp_path)


@pytest.fixture
def minicpmo_checkpoint(tmp_path):
    from flagmega.compiler.models.minicpm_o.config import HEAD_KEY, MODEL_PREFIX, MiniCpmOConfig

    raw = model_config()
    config = MiniCpmOConfig.parse(raw)
    assert config.rotary_dim == 16
    assert config.layer_types == ("linear_attention",) * 3 + ("full_attention",)
    weights = {
        MODEL_PREFIX + "embed_tokens.weight": torch.zeros((64, 256), dtype=torch.bfloat16),
        MODEL_PREFIX + "norm.weight": torch.zeros(256, dtype=torch.bfloat16),
        HEAD_KEY: torch.zeros((64, 256), dtype=torch.bfloat16),
    }

    def nvfp4(stem, rows, width, global_scale=4.0):
        weights[stem + "weight_packed"] = torch.full((rows, width // 2), 0x32, dtype=torch.uint8)
        weights[stem + "weight_scale"] = torch.ones((rows, width // 16)).to(torch.float8_e4m3fn)
        weights[stem + "weight_global_scale"] = torch.tensor([global_scale])

    for index, kind in enumerate(config.layer_types):
        prefix = MODEL_PREFIX + f"layers.{index}."
        for key, storage in config.weight_types(kind).items():
            shape = tuple(axis.fixed_value for axis in storage.shape)
            if key.startswith("mlp.experts."):
                continue
            if key.startswith("mlp.shared_expert.") or key.startswith("self_attn.") and "_proj." in key:
                nvfp4(prefix + key.removesuffix("weight"), *shape,
                      global_scale=8.0 if "shared_expert.up_proj" in key else 4.0)
            else:
                weights[prefix + key] = torch.zeros(shape, dtype=torch.bfloat16)
        if kind == "full_attention":
            qg = weights[prefix + "self_attn.q_proj.weight_packed"]
            qg.reshape(config.num_attention_heads, 2, config.head_dim, -1)[:, 1].fill_(0x21)
            weights[prefix + "self_attn.k_proj.weight_packed"].fill_(0x44)
            weights[prefix + "self_attn.v_proj.weight_packed"].fill_(0x55)
        for expert in range(config.num_experts):
            for part in ("gate", "up", "down"):
                nvfp4(prefix + f"mlp.experts.{expert}.{part}_proj.", 256, 256)

    (tmp_path / "config.json").write_text(json.dumps(raw))
    save_file(weights, tmp_path / "model.safetensors")
    return tmp_path


def test_compressed_tensors_text_import(minicpmo_checkpoint, monkeypatch):
    from flagmega.compiler.core.evaluator import CheckpointWeightResolver
    from flagmega.compiler.core.evaluator.backends.torch_backend import materialize_constant_recipe
    from flagmega.compiler.core.importer.core.checkpoint import DirectoryCheckpoint
    from flagmega.compiler.core.passes.core.constants import freeze_constant_islands
    from flagmega.compiler.core.passes.core.plan_offload import OffloadOptions, plan_offload
    from flagmega.compiler.models.minicpm_o.config import HEAD_KEY, MODEL_PREFIX, MiniCpmOConfig
    from flagmega.ir.formats.quantized import decode_native_rows

    monkeypatch.delenv("FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS", raising=False)
    monkeypatch.setenv("FLAGMEGA_MINICPM_ATTN_Q6K", "1")
    monkeypatch.setenv("FLAGMEGA_MINICPM_KV_QUANT", "fp8_e4m3")
    tmp_path = minicpmo_checkpoint
    config = MiniCpmOConfig.parse(model_config())
    module = verify_module(import_model(tmp_path), expected_stage="imported", expected_dialect="high_level")
    assert [(spec.id, spec.ranges["tokens"]) for spec in shape_bucket_specs(module.metadata["shape_bucket"])] == [
        ("small_t", (1, 16)), ("prefill_short", (17, 2048)), ("prefill", (2049, 16384)),
    ]
    assert module.metadata["has_qsa_index"] is False
    assert module.metadata["max_sequence_length"] == 262400
    host = module.metadata["host_staging_tables"]
    assert host["tables"] == ()
    assert host["token_embedding"]["rows_parameter_index"] == 3
    assert module.metadata["dflash_head_key"] == HEAD_KEY
    assert module.metadata["int8_head_bit_planes"] == "dp4a_3_3_2"
    assert set(module.metadata["nvfp4_repacked_projections"]) == {
        f"self_attn.{part}_proj.weight" for part in ("q", "k", "v", "o")
    }
    assert not any(node.attrs.get("key") == MODEL_PREFIX + "embed_tokens.weight" for node in module.nodes)
    entry = module.function_map["main"]
    paged = paged_attention_state_config_from_type(module.node_map[entry.parameters[2]].type)
    assert paged.cache_dtype == DType.BFLOAT16
    assert paged.kv_quant is None
    taps = module.node_map[entry.outputs[-2]]
    assert taps.inputs == ("layer_3_output",)
    assert taps.type == module.node_map["layer_3_output"].type
    assert taps.type.dtype == DType.BFLOAT16
    assert module.node_map[entry.outputs[-1]].type.dtype == DType.FLOAT32
    matmuls = {node.id for node in module.nodes if node.op == "math.matmul"}
    assert {"linear_attention_qkvzba", "full_attention_qkvg", "moe_shared_gate_up"} <= matmuls
    assert {"linear_attention_qkv", "full_attention_query_gate", "full_attention_k_flat"}.isdisjoint(matmuls)

    banked = plan_offload(module, None, OffloadOptions("host", 14500, dynamic_expert_slots=1))
    assert banked.metadata["nvfp4_dynamic_slots"] == 1
    bank = banked.metadata["expert_bank"]["nvfp4"]
    assert (bank["num_layers"], bank["num_experts"], bank["top_k"]) == (4, 2, 1)
    frozen = freeze_constant_islands(banked)
    scale_key = f"{MODEL_PREFIX}layers.0.mlp.shared_expert.gate_proj.weight_global_scale"
    recipe = next(recipe for recipe in frozen.constant_recipes
                  if any(node.attrs.get("key") == scale_key for node in recipe.nodes))
    scale2, = materialize_constant_recipe(
        frozen, recipe, CheckpointWeightResolver(DirectoryCheckpoint(tmp_path)),
    )
    expected_scales = torch.tensor([0.25, 0.125]).repeat_interleave(config.shared_intermediate_size)
    torch.testing.assert_close(scale2, expected_scales, rtol=0, atol=0)
    query_key = f"{MODEL_PREFIX}layers.3.self_attn.q_proj.weight_packed"
    query = next(recipe for recipe in frozen.constant_recipes
                 if any(node.attrs.get("key") == query_key for node in recipe.nodes))
    packed, = materialize_constant_recipe(frozen, query, CheckpointWeightResolver(DirectoryCheckpoint(tmp_path)))
    decoded = decode_native_rows(packed, "Q6_K", logical_k=256)
    assert decoded.shape[0] == 2 * config.query_size + 2 * config.kv_size
    starts = [0, config.query_size, config.query_size + config.kv_size,
              config.query_size + 2 * config.kv_size]
    torch.testing.assert_close(decoded[starts, :2],
                               torch.tensor([[0.25, 0.375], [0.5, 0.5], [0.75, 0.75], [0.125, 0.25]]),
                               atol=0.01, rtol=0)


@pytest.mark.parametrize(("value", "message"), [
    ("x", "integer"), ("-1", "out of range"), ("4", "out of range"),
    ("1,1", "Duplicate"), ("3", "DSpark tap"), ("0,1,2,3", "all layers"),
])
def test_invalid_shared_only_moe_layers(minicpmo_checkpoint, monkeypatch, value, message):
    monkeypatch.setenv("FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS", value)
    with pytest.raises(ImporterError, match=message):
        import_model(minicpmo_checkpoint)


def test_shared_only_moe_layers_skip_router_and_expert_bindings(minicpmo_checkpoint, monkeypatch):
    from flagmega.compiler.models.minicpm_o.config import MODEL_PREFIX

    monkeypatch.setenv("FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS", " 2, 0 ")
    module = import_model(minicpmo_checkpoint)
    assert module.metadata["shared_only_moe_layers"] == (0, 2)
    assert module.function_map["shared_moe"].attrs == module.function_map["moe"].attrs
    assert [module.node_map[f"layer_{index}_output"].attrs["callee"] for index in range(4)] == [
        "shared_moe", "moe", "shared_moe", "moe",
    ]
    keys = {node.attrs.get("key", "") for node in module.nodes}
    for layer in range(4):
        prefix = f"{MODEL_PREFIX}layers.{layer}.mlp."
        assert (prefix + "gate.weight" in keys) == (layer in (1, 3))
        assert any(key.startswith(prefix + "experts.") for key in keys) == (layer in (1, 3))
        assert prefix + "shared_expert_gate.weight" in keys
    assert module.node_map["dflash_taps"].inputs == ("layer_3_output",)

    single_layer = import_model_layer(minicpmo_checkpoint, layer=2)
    assert "shared_moe" in single_layer.function_map
    assert "moe" not in single_layer.function_map
    assert "shared_moe" not in import_model_layer(minicpmo_checkpoint, layer=1).function_map


def test_empty_shared_only_moe_layers_preserve_default_import(minicpmo_checkpoint, monkeypatch):
    setting = "FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS"
    monkeypatch.delenv(setting, raising=False)
    default = import_model(minicpmo_checkpoint)
    monkeypatch.setenv(setting, "  ")
    empty = import_model(minicpmo_checkpoint)
    assert default.semantic_hash == empty.semantic_hash
    assert default.metadata == empty.metadata
    assert "shared_only_moe_layers" not in default.metadata
    assert "shared_moe" not in default.function_map
    assert [default.node_map[f"layer_{index}_output"].attrs["callee"] for index in range(4)] == ["moe"] * 4
