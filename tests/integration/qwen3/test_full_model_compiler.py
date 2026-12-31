# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import vectorized_graph
from flagmega.compiler import Compiler
from flagmega.artifacts import write_artifact
from flagmega.compiler.core.codegen.triton import describe_tir_package
from flagmega.compiler.models.qwen3 import import_qwen3_model
from flagmega.compiler.core.options import CompileOptions
from flagmega import ir as fm
from flagmega.runtime import (
    GeneratedTirPagedAttentionModelModule,
    load,
)

from tests.integration.qwen3.helpers import full_checkpoint


def test_two_layer_model_compiles_to_shared_decode_and_preserves_state_abi(tmp_path):
    checkpoint = full_checkpoint(num_hidden_layers=2)
    model = import_qwen3_model(checkpoint)
    result = Compiler(CompileOptions(shape_bucket_segment=0)).compile(model).module
    assert result.stage == "bufferized_tir"

    descriptor = describe_tir_package(result)
    assert result.metadata["codegen_package_plan"]["kind"] == "tir_call_graph"
    assert descriptor["grid"] == [128, 1, 1]
    calls = [event for event in descriptor["entry_events"] if event["kind"] == "function_call"]
    first, second = (event for event in calls if event["callee"] == "decode_layer")
    assert first["symbol"] == second["symbol"]
    assert first["arguments"] != second["arguments"]
    assert result.function_map["decode_layer"].attrs["noinline"]

    artifact = write_artifact(result, tmp_path / "model", target="nvidia-sm90", checkpoint=checkpoint,
                              emit_executable=True)
    runtime = load(artifact)
    assert isinstance(runtime, GeneratedTirPagedAttentionModelModule)
    assert runtime.state_config.num_layers == 2
    plan = fm.verify_buffer_plan(result)
    state, = (node for node in result.function_map[result.entry].parameters
              if isinstance(result.node_map[node].type, fm.RefType))
    assert dict(plan.entry_outputs)["updated_state"] == dict(plan.entry_inputs)[state]


def test_vectorization_optimizes_the_reusable_decode_body_once():
    module = import_qwen3_model(full_checkpoint(num_hidden_layers=3))

    compiler = Compiler()
    vectorized = vectorized_graph(compiler, module)

    compute = vectorized.node_map["decode_layer_after_attention.vectorized.compute"]
    assert compute.metadata["vectorization_inputs"] == (
        "decode_layer_hidden",
        "decode_layer_attention_output",
    )
    assert sum(node.op == "builtin.call" for node in vectorized.nodes) == 3


def test_reusable_decoder_binds_each_layers_projection_weights():
    module = import_qwen3_model(full_checkpoint(num_hidden_layers=2))
    formals = module.function_map["decode_layer"].parameters
    for projection in ("q", "k", "v"):
        position = formals.index(f"decode_layer_{projection}_weight")
        for layer in range(2):
            call = module.node_map[f"layer_{layer}_decode_layer_call"]
            weight = module.node_map[call.inputs[position]]
            assert weight.op == "builtin.weight"
            assert weight.attrs["key"] == f"model.layers.{layer}.self_attn.{projection}_proj.weight"
