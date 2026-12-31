# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from flagmega.errors import ArtifactError, CodegenError, ImporterError
from flagmega.compiler import Compiler
from flagmega.artifacts import load_artifact, verify_rdata, write_artifact
from flagmega.compiler.core.evaluator import (
    CheckpointWeightResolver,
    TorchEvaluator,
    block_scaled_linear,
    create_gdn_state,
    rms_norm,
)
from flagmega.compiler.core.importer import DirectoryCheckpoint, MemoryCheckpoint, TensorInfo
from flagmega.compiler.models.qwen3_5 import Qwen35Layer0Importer
from flagmega.ir import DType, verify_buffer_plan
from flagmega.compiler.core.options import CompileOptions
from flagmega.runtime import (
    GeneratedTirGatedDeltaNetModule,
    create_tir_runtime,
    load as load_runtime,
)
from flagmega.compiler.core.codegen.triton import describe_tir_package
from flagmega.abi.package.distribution import requires_distributed_grid
from tests.devices import is_nvidia_sm90

torch = pytest.importorskip("torch")

_PREFIX = "model.language_model.layers.0."
_EMBEDDING_KEY = "model.language_model.embed_tokens.weight"


def _config() -> dict[str, object]:
    return {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "layer_types": ["linear"],
        "vocab_size": 32,
        "pad_token_id": 0,
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "intermediate_size": 16,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 3,
        "rms_norm_eps": 1e-6,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "weight_block_size": [4, 4],
        },
    }


def _tensor_specs() -> dict[str, tuple[tuple[int, ...], DType]]:
    relative = {
        "input_layernorm.weight": ((8, ), DType.BFLOAT16),
        "linear_attn.in_proj_qkv.weight": ((16, 8), DType.FLOAT8_E4M3FN),
        "linear_attn.in_proj_qkv.weight_scale_inv": ((4, 2), DType.FLOAT32),
        "linear_attn.in_proj_z.weight": ((8, 8), DType.FLOAT8_E4M3FN),
        "linear_attn.in_proj_z.weight_scale_inv": ((2, 2), DType.FLOAT32),
        "linear_attn.in_proj_b.weight": ((2, 8), DType.BFLOAT16),
        "linear_attn.in_proj_a.weight": ((2, 8), DType.BFLOAT16),
        "linear_attn.conv1d.weight": ((16, 1, 3), DType.BFLOAT16),
        "linear_attn.A_log": ((2, ), DType.FLOAT32),
        "linear_attn.dt_bias": ((2, ), DType.FLOAT32),
        "linear_attn.norm.weight": ((4, ), DType.BFLOAT16),
        "linear_attn.out_proj.weight": ((8, 8), DType.FLOAT8_E4M3FN),
        "linear_attn.out_proj.weight_scale_inv": ((2, 2), DType.FLOAT32),
        "post_attention_layernorm.weight": ((8, ), DType.BFLOAT16),
        "mlp.gate_proj.weight": ((16, 8), DType.FLOAT8_E4M3FN),
        "mlp.gate_proj.weight_scale_inv": ((4, 2), DType.FLOAT32),
        "mlp.up_proj.weight": ((16, 8), DType.FLOAT8_E4M3FN),
        "mlp.up_proj.weight_scale_inv": ((4, 2), DType.FLOAT32),
        "mlp.down_proj.weight": ((8, 16), DType.FLOAT8_E4M3FN),
        "mlp.down_proj.weight_scale_inv": ((2, 4), DType.FLOAT32),
    }
    return {
        _EMBEDDING_KEY: ((32, 8), DType.BFLOAT16),
        **{_PREFIX + name: spec
           for name, spec in relative.items()},
    }


def _torch_dtype(dtype: DType):
    return {
        DType.BFLOAT16: torch.bfloat16,
        DType.FLOAT32: torch.float32,
        DType.FLOAT8_E4M3FN: torch.float8_e4m3fn,
    }[dtype]


def _memory_checkpoint(*, wrong_qkv_scale: bool = False) -> MemoryCheckpoint:
    generator = torch.Generator().manual_seed(20250831)
    infos = {}
    values = {}
    for key, (shape, dtype) in _tensor_specs().items():
        if wrong_qkv_scale and key.endswith("in_proj_qkv.weight_scale_inv"):
            shape = (1, 1)
        infos[key] = TensorInfo(key, dtype, shape, "layer-0.safetensors")
        if dtype == DType.FLOAT8_E4M3FN:
            value = (torch.randn(shape, generator=generator) * 0.125).to(torch.float8_e4m3fn)
        elif key.endswith("weight_scale_inv"):
            value = torch.full(shape, 0.125, dtype=torch.float32)
        elif key.endswith("layernorm.weight") or key.endswith("linear_attn.norm.weight"):
            value = torch.zeros(shape, dtype=_torch_dtype(dtype))
        elif key.endswith("A_log"):
            value = torch.zeros(shape, dtype=torch.float32)
        else:
            value = (torch.randn(shape, generator=generator) * 0.05).to(_torch_dtype(dtype))
        values[key] = value
    return MemoryCheckpoint(_config(), infos, values)


def test_qwen_layer0_import_builds_stateful_fp8_module():
    checkpoint = _memory_checkpoint()
    importer = Qwen35Layer0Importer(checkpoint, revision="unit-revision")
    module = importer.import_module()

    assert module.stage == "imported"
    assert module.dialect == "high_level"
    assert module.metadata["architecture"] == "Qwen3_5ForConditionalGeneration"
    assert module.metadata["revision"] == "unit-revision"
    assert module.function_map["main"].parameters == ("input_ids", "gdn_state")
    output, state = module.function_map["main"].outputs
    assert output == "output"
    assert module.node_map[state].inputs == ("gated_delta_net",)
    assert len([node for node in module.nodes if node.op == "builtin.weight"]) == 21
    assert module.node_map["token_embedding"].op == "nn.embedding"
    assert module.node_map["token_embedding"].attrs["padding_idx"] == 0
    gdn = module.node_map["gated_delta_net"]
    assert gdn.effect.resource == "gated_delta_net_state"
    assert gdn.attrs["num_value_heads"] == 2


def test_qwen_importer_accepts_huggingface_text_config_nesting():
    checkpoint = _memory_checkpoint()
    nested_config = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            key: value
            for key, value in checkpoint.config.items()
            if key not in {"model_type", "architectures", "quantization_config"}
        },
        "quantization_config": checkpoint.config["quantization_config"],
    }
    nested_checkpoint = MemoryCheckpoint(
        nested_config,
        {key: checkpoint.tensor_info(key)
         for key in checkpoint.keys},
        {key: checkpoint.load_tensor(key)
         for key in checkpoint.keys},
    )

    importer = Qwen35Layer0Importer(nested_checkpoint)

    assert importer.config.hidden_size == 8
    assert importer.config.num_value_heads == 2
    assert importer.import_module().metadata["hidden_size"] == 8


def test_qwen_importer_distinguishes_language_layer_from_mtp_layer_namespace():
    checkpoint = _memory_checkpoint()
    infos = {key: checkpoint.tensor_info(key) for key in checkpoint.keys}
    decoy = "mtp.layers.0.input_layernorm.weight"
    infos[decoy] = TensorInfo(decoy, DType.BFLOAT16, (8, ), "mtp.safetensors")
    with_mtp = MemoryCheckpoint(
        checkpoint.config,
        infos,
        {key: checkpoint.load_tensor(key)
         for key in checkpoint.keys},
    )

    importer = Qwen35Layer0Importer(with_mtp)

    assert importer.layer_prefix == _PREFIX


def test_qwen_layer0_evaluator_updates_explicit_state_and_is_finite():
    checkpoint = _memory_checkpoint()
    importer = Qwen35Layer0Importer(checkpoint)
    module = importer.import_module()
    evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint))
    state = create_gdn_state(importer.config)
    input_ids = torch.tensor([7], dtype=torch.int32)

    output0, returned_state0 = evaluator.run(module, {"input_ids": input_ids, "gated_delta_net_state": state})
    recurrent0 = state.recurrent.clone()
    convolution0 = state.convolution.clone()
    output1, returned_state1 = evaluator.run(module, {"input_ids": input_ids, "gated_delta_net_state": state})

    assert output0.shape == (1, 8)
    assert output0.dtype == torch.bfloat16
    assert torch.isfinite(output0.float()).all()
    assert torch.isfinite(output1.float()).all()
    assert returned_state0 is state
    assert returned_state1 is state
    assert not torch.equal(convolution0, state.convolution)
    assert not torch.equal(recurrent0, state.recurrent)


def test_qwen_layer_compiles_to_single_entry_bufferized_tir_without_agent():
    module = Qwen35Layer0Importer(_memory_checkpoint()).import_module()

    result = Compiler(CompileOptions(shape_bucket_segment=0)).compile(module)
    plan = verify_buffer_plan(result.module)

    assert result.module.stage == "bufferized_tir"
    assert result.module.dialect == "bufferized_tir"
    assert result.module.metadata["launch_contract"]["kind"] == "single_prepared_entry"
    distribution_records = [
        record for record in result.module.selections if record.point_id.startswith("distribution.")
    ]
    assert distribution_records
    # Provider ids are descriptive and need not end in ``.replicated``.
    # The materialized SBP types, rather than an id naming convention,
    # define whether the program actually needs a distributed grid.
    assert result.module.metadata["launch_contract"]["cooperative_grid"] == requires_distributed_grid(result.module)
    assert result.module.metadata["auto_distribution"]["solver"] == "ortools-cp-sat"
    package = result.module.metadata["codegen_package_plan"]
    assert package["kind"] == "tir_call_graph"
    assert any(call["family"] == "quantized_matmul" for call in package["calls"])
    descriptor = describe_tir_package(result.module)
    assert descriptor["grid"][0] > 0
    assert descriptor["num_warps"] == result.module.metadata["launch_contract"]["num_warps"]
    runtime = create_tir_runtime(
        Path("."),
        {"codegen": {**descriptor, "kind": "tir_call_graph/v1"}},
        result.module,
        object(),
    )
    assert isinstance(runtime, GeneratedTirGatedDeltaNetModule)
    external = [argument["buffer"] for argument in runtime.external_arguments]
    assert external[:5] == [
        "input_ids",
        "gdn_state.convolution",
        "gdn_state.recurrent",
        "gdn_state.state_slots",
        "gdn_state.query_start_loc",
    ]
    output_id = result.module.function_map[result.module.entry].outputs[0]
    assert external[-1] == dict(plan.entry_outputs)[output_id][0]
    assert runtime.external_arguments[-1]["role"] == "result"
    input_state_buffers = dict(plan.entry_inputs)["gdn_state"]
    output_state_buffers = dict(plan.entry_outputs)[result.module.function_map[result.module.entry].outputs[-1]]
    assert output_state_buffers == input_state_buffers


def test_qwen_artifact_packs_and_verifies_deterministic_rdata(tmp_path):
    checkpoint = _memory_checkpoint()
    module = Compiler().compile(Qwen35Layer0Importer(checkpoint).import_module()).module

    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", checkpoint=checkpoint)
    index = verify_rdata(artifact / "assets")
    manifest, loaded = load_artifact(artifact)

    plan = verify_buffer_plan(loaded)
    assert {entry["buffer"] for entry in index["entries"]} == {
        buffer.id for buffer in plan.buffers if buffer.weight_key and buffer.alias_of is None
    }
    assert index["nbytes"] == module.metadata["buffer_plan"]["rdata_bytes"]
    assert manifest["rdata"]["sha256"] == index["sha256"]
    assert loaded.semantic_hash == module.semantic_hash


def test_qwen_executable_requires_explicit_checkpoint_for_rdata(tmp_path):
    module = Compiler().compile(Qwen35Layer0Importer(_memory_checkpoint()).import_module()).module

    with pytest.raises(ArtifactError, match="--checkpoint"):
        write_artifact(
            module,
            tmp_path / "missing-rdata",
            target="nvidia-sm90",
            emit_executable=True,
        )


def test_tir_renderer_rejects_an_unmaterialized_agent_override():
    compiler = Compiler(CompileOptions(shape_bucket_segment=0))
    module = compiler.compile(Qwen35Layer0Importer(_memory_checkpoint()).import_module()).module
    point = next(point for point in module.selection_points if point.id == "tir.mlp_down")
    actual = module.selection_map[point.id].candidate_id
    candidate = next(item for item in point.candidates if item.id == actual)
    alternate = replace(candidate, id=f"{candidate.id}.override")
    module = replace(module, selection_points=tuple(
        replace(item, candidates=(*item.candidates, alternate)) if item.id == point.id else item
        for item in module.selection_points
    ))
    overridden = replace(
        module,
        selections=tuple(
            replace(record, candidate_id=alternate.id, origin="agent", policy="agent")
            if record.point_id == point.id
            else record
            for record in module.selections
        ),
    )

    with pytest.raises(CodegenError, match="does not match materialized KernelDispatch"):
        describe_tir_package(overridden)


@pytest.mark.gpu
def test_synthetic_qwen_executable_matches_reference_on_h800(tmp_path):
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required for the Qwen executable integration test")
    from flagmega.compiler.core.importer.core.ragged import RaggedBatch
    from flagmega.ir.schemas.states.gdn import gdn_state_config_from_type

    checkpoint = _memory_checkpoint()
    importer = Qwen35Layer0Importer(checkpoint, batch=RaggedBatch(1, 1))
    imported = importer.import_module()
    compiled = Compiler().compile(imported).module
    artifact = write_artifact(
        compiled,
        tmp_path / "qwen-artifact",
        target="nvidia-sm90",
        checkpoint=checkpoint,
        emit_executable=True,
    )
    manifest, _ = load_artifact(artifact)
    assert manifest["codegen"]["kind"] == "tir_call_graph/v1"
    assert manifest["codegen"]["renderer_spec"] == "bufferized-tir"
    assert "source_provenance" not in manifest["codegen"]
    templates = {(value["kernel"], value["variant"]) for value in manifest["codegen"]["kernel_template_specs"]}
    assert {
        ("quantized_matmul", "portable"), ("embedding", "decode"),
        ("gdn_convolution", "persistent"), ("gated_delta_net", "portable"),
        ("elementwise", "silu"), ("elementwise", "mul"),
    } <= templates
    config = gdn_state_config_from_type(compiled.node_map["gdn_state"].type)

    def new_state(device):
        return create_gdn_state(config, device=device).bind_batch(
            state_slots=torch.zeros((1,), dtype=torch.int32, device=device),
            query_start_loc=torch.arange(2, dtype=torch.int32, device=device),
        )

    runtime_state = new_state("cuda:0")
    input_ids_cpu = torch.tensor([27], dtype=torch.int32)
    reference_state = new_state("cpu")
    input_ids_cuda = input_ids_cpu.to("cuda:0")
    output_cuda = torch.empty((1, 8), dtype=torch.bfloat16, device="cuda:0")
    values = {"input_ids": input_ids_cuda}
    values.update({f"gdn_state.{field}": value for field, value in runtime_state.tensor_fields().items()})
    evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint))
    with load_runtime(artifact, device="cuda:0") as runtime:
        arguments = tuple(output_cuda if spec["role"] == "result" else values[spec["buffer"]]
                          for spec in runtime.external_arguments)
        runtime.prepare(*arguments)
        for _ in range(2):
            reference_output, _ = evaluator.run(
                imported, {"input_ids": input_ids_cpu, "gated_delta_net_state": reference_state},
            )
            runtime.run_into(*arguments)
            torch.cuda.synchronize()
            assert runtime.prepare_count == 1
            torch.testing.assert_close(output_cuda.cpu().float(), reference_output.float(), atol=0.05, rtol=0.05)
            torch.testing.assert_close(runtime_state.convolution.cpu().float(), reference_state.convolution.float(),
                                       atol=0.02, rtol=0.02)
            torch.testing.assert_close(runtime_state.recurrent.cpu(), reference_state.recurrent,
                                       atol=0.02, rtol=0.02)


def test_rms_norm_matches_explicit_formula():
    hidden = torch.tensor([[0.25, -0.5, 1.0, -2.0]], dtype=torch.bfloat16)
    weight = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.bfloat16)
    actual = rms_norm(hidden, weight, epsilon=1e-6, weight_bias=1.0)
    variance = hidden.float().pow(2).mean(dim=-1, keepdim=True)
    expected = (hidden.float() * torch.rsqrt(variance + 1e-6)).to(torch.bfloat16)
    expected = expected * (weight + 1.0)
    torch.testing.assert_close(actual, expected)


def test_block_scaled_linear_zero_activation_has_no_nan():
    value = torch.zeros((1, 8), dtype=torch.bfloat16)
    weight = torch.ones((8, 8), dtype=torch.float8_e4m3fn)
    scale = torch.ones((2, 2), dtype=torch.float32)
    output = block_scaled_linear(value, weight, scale, block_n=4, block_k=4)
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.isfinite(output.float()).all()


def test_importer_rejects_checkpoint_scale_shape_at_source():
    with pytest.raises(ImporterError, match="weight_scale_inv.*must have shape"):
        Qwen35Layer0Importer(_memory_checkpoint(wrong_qkv_scale=True)).import_module()


def test_directory_checkpoint_reads_safetensors_metadata_and_values(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    (tmp_path / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    tensor = torch.arange(8, dtype=torch.bfloat16)
    key = _PREFIX + "input_layernorm.weight"
    safetensors_torch.save_file({key: tensor}, tmp_path / "model.safetensors")

    checkpoint = DirectoryCheckpoint(tmp_path)
    info = checkpoint.tensor_info(key)

    assert checkpoint.keys == (key, )
    assert info.dtype == DType.BFLOAT16
    assert info.shape == (8, )
    assert info.source == "model.safetensors"
    torch.testing.assert_close(checkpoint.load_tensor(key), tensor)
