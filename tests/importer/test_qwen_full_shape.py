# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in H800 regression for the exact Qwen3.8-27B layer-0 shapes."""

from __future__ import annotations

import os

import pytest

from flagmega.artifacts import write_artifact
from flagmega.compiler.core.codegen.triton import (
    describe_tir_package,
    render_tir_package,
)
from flagmega.compiler import Compiler
from flagmega.compiler.core.importer import TensorInfo
from flagmega.compiler.models.qwen3_5 import Qwen35Layer0Importer
from flagmega.ir import DType
from flagmega.compiler.core.options import CompileOptions
from flagmega.runtime import load as load_runtime
from tests.devices import is_nvidia_sm90

torch = pytest.importorskip("torch")

_PREFIX = "model.language_model.layers.0."
_EMBEDDING_KEY = "model.language_model.embed_tokens.weight"


class _ZeroFullShapeCheckpoint:

    def __init__(self) -> None:
        self._config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {
                "layer_types": ["linear_attention"],
                "vocab_size": 248320,
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "rms_norm_eps": 1e-6,
            },
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "fmt": "e4m3",
                "weight_block_size": [128, 128],
            },
        }
        self._infos = {
            _PREFIX + name: TensorInfo(_PREFIX + name, dtype, shape, "synthetic-full-shape.safetensors")
            for name, shape, dtype in (
                ("input_layernorm.weight", (5120, ), DType.BFLOAT16),
                ("linear_attn.in_proj_qkv.weight", (10240, 5120), DType.FLOAT8_E4M3FN),
                ("linear_attn.in_proj_qkv.weight_scale_inv", (80, 40), DType.FLOAT32),
                ("linear_attn.in_proj_z.weight", (6144, 5120), DType.FLOAT8_E4M3FN),
                ("linear_attn.in_proj_z.weight_scale_inv", (48, 40), DType.FLOAT32),
                ("linear_attn.in_proj_b.weight", (48, 5120), DType.BFLOAT16),
                ("linear_attn.in_proj_a.weight", (48, 5120), DType.BFLOAT16),
                ("linear_attn.conv1d.weight", (10240, 1, 4), DType.BFLOAT16),
                ("linear_attn.A_log", (48, ), DType.FLOAT32),
                ("linear_attn.dt_bias", (48, ), DType.FLOAT32),
                ("linear_attn.norm.weight", (128, ), DType.BFLOAT16),
                ("linear_attn.out_proj.weight", (5120, 6144), DType.FLOAT8_E4M3FN),
                ("linear_attn.out_proj.weight_scale_inv", (40, 48), DType.FLOAT32),
                ("post_attention_layernorm.weight", (5120, ), DType.BFLOAT16),
                ("mlp.gate_proj.weight", (17408, 5120), DType.FLOAT8_E4M3FN),
                ("mlp.gate_proj.weight_scale_inv", (136, 40), DType.FLOAT32),
                ("mlp.up_proj.weight", (17408, 5120), DType.FLOAT8_E4M3FN),
                ("mlp.up_proj.weight_scale_inv", (136, 40), DType.FLOAT32),
                ("mlp.down_proj.weight", (5120, 17408), DType.FLOAT8_E4M3FN),
                ("mlp.down_proj.weight_scale_inv", (40, 136), DType.FLOAT32),
            )
        }
        self._infos[_EMBEDDING_KEY] = TensorInfo(
            _EMBEDDING_KEY,
            DType.BFLOAT16,
            (248320, 5120),
            "synthetic-embedding.safetensors",
        )

    @property
    def config(self):
        return self._config

    @property
    def keys(self):
        return tuple(sorted(self._infos))

    def tensor_info(self, key):
        return self._infos[key]

    def load_tensor(self, key, *, device="cpu"):
        info = self._infos[key]
        dtype = {
            DType.BFLOAT16: torch.bfloat16,
            DType.FLOAT32: torch.float32,
            DType.FLOAT8_E4M3FN: torch.float8_e4m3fn,
        }[info.dtype]
        if key.endswith("weight_scale_inv"):
            return torch.ones(info.shape, dtype=dtype, device=device)
        return torch.zeros(info.shape, dtype=dtype, device=device)


def test_qwen3_8_27b_sharded_codegen_uses_local_projection_and_state_abi():
    compiler = Compiler(CompileOptions(shape_bucket_segment=0))
    compiled = compiler.compile(Qwen35Layer0Importer(_ZeroFullShapeCheckpoint()).import_module()).module

    assert compiled.metadata["launch_contract"]["cooperative_grid"] is True
    package = compiled.metadata["codegen_package_plan"]
    assert package["kind"] == "tir_call_graph"
    descriptor = describe_tir_package(compiled)
    calls = [call for program in descriptor.get("programs", ()) for call in program["render_calls"]]
    calls = calls or descriptor["render_calls"]
    qkv, = [call for call in calls if call["family"] == "quantized_matmul"
            and call["outputs"][0]["buffers"][0]["abi"]["logical_shape"] == (1, 10240)]
    codes, scales = qkv["inputs"][1]["buffers"]
    assert codes["abi"]["scalar_dtype"] == "float8_e4m3fn"
    assert scales["abi"]["logical_shape"] == (80, 40)
    recurrent, = [call for call in calls if call["family"] == "gated_delta_net"]
    state, = [param for param in recurrent["inputs"] if param["formal"] == "state"]
    assert state["buffers"][1]["abi"]["logical_shape"][-3:-1] == (48, 128)

    source = render_tir_package(descriptor, "flagmega-test")
    compile(source, "generated_qwen3_8_layer.py", "exec")


@pytest.mark.skipif(
    os.environ.get("FLAGMEGA_RUN_FULL_SHAPE") != "1",
    reason="set FLAGMEGA_RUN_FULL_SHAPE=1 to run the >3GB exact-shape H800 regression",
)
@pytest.mark.gpu
def test_qwen3_8_27b_fp8_exact_shape_single_entry_runs_twice(tmp_path):
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    checkpoint = _ZeroFullShapeCheckpoint()
    imported = Qwen35Layer0Importer(checkpoint, revision="synthetic-zero-full-shape").import_module()
    compiled = Compiler().compile(imported).module
    artifact = write_artifact(
        compiled,
        tmp_path / "qwen3.8-27b-fp8-layer0",
        target="nvidia-sm90",
        checkpoint=checkpoint,
        emit_executable=True,
    )
    runtime = load_runtime(artifact, device="cuda:0")
    input_ids = torch.tensor([1], dtype=torch.int32, device="cuda:0")
    output = torch.empty((1, 5120), dtype=torch.bfloat16, device="cuda:0")
    state = runtime.create_state()

    runtime.prepare(input_ids, state, output=output)
    runtime.run_into(output, input_ids, state)
    runtime.run_into(output, input_ids, state)
    torch.cuda.synchronize()

    assert runtime.prepare_count == 1
    assert runtime.resource_report["spill_bytes"] == 0
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.equal(state.convolution, torch.zeros_like(state.convolution))
    assert torch.equal(state.recurrent, torch.zeros_like(state.recurrent))
