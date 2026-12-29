# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify both Qwen4 buckets on a CPU-only host."""

import json
import struct
from collections import Counter

import pytest
import torch
from safetensors.torch import load_file, save_file

from flagmega.compiler.models.qwen4_moe.config import Qwen4MoeConfig
from tests.importer.test_qwen4_modelopt import PREFIX, enlarge_mini_experts, fp8_ple, modelopt_checkpoint  # noqa: F401
from flagmega.runtime.backends.triton.tests.test_dynamic_shape_triton_e2e import cli


@pytest.fixture
def hybrid_checkpoint(modelopt_checkpoint):  # noqa: F811
    root = modelopt_checkpoint
    enlarge_mini_experts(root)
    config_path = root / "config.json"
    config = json.loads(config_path.read_text())
    # Preserve the head geometry required by the native SM120 prefill kernels.
    config["text_config"].update(
        hidden_size=512, num_attention_heads=16, head_dim=256, linear_num_key_heads=16,
        linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
        indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048,
        ple_layer_ids=[2], ple_embed_dim=64, shared_expert_intermediate_size=512,
    )
    config_path.write_text(json.dumps(config))

    quant_path = root / "hf_quant_config.json"
    quant = json.loads(quant_path.read_text())
    layers = quant["quantization"]["quantized_layers"]
    first, second = (f"{PREFIX}layers.{i}." for i in range(2))
    table = "ple.ple_embedding.ngram_embedding"
    layers[second + table] = layers.pop(first + table)
    quant_path.write_text(json.dumps(quant))

    path = root / "model.safetensors"
    weights = load_file(path)
    for name in tuple(weights):
        if name.startswith(first + "ple."):
            value = weights.pop(name)
            if name.startswith(first + table) and name.endswith(".weight"):
                value = value.view(torch.uint8).repeat(1, 16).view(value.dtype)
            weights[second + name.removeprefix(first)] = value

    for name, value in weights.items():
        if ".mlp.experts." in name and value.ndim == 2:
            repeats = (2, 1) if ".down_proj." in name else (1, 2)
            weights[name] = value.view(torch.uint8).repeat(*repeats).view(value.dtype)
    for name in (PREFIX + "embed_tokens.weight", "lm_head.weight"):
        weights[name] = weights[name].repeat(1, 2)

    model = Qwen4MoeConfig.parse(config, modelopt=True)
    generator = torch.Generator().manual_seed(42)
    for prefix, types in (
        (second, model.ple_types()),
        (PREFIX, model.hc_types("hyper_connection_mixer", inject=False)),
        *((f"{PREFIX}layers.{i}.", model.weight_types(kind)) for i, kind in enumerate(model.layer_types)),
    ):
        for name, type_ in types.items():
            if not name.startswith("mlp.experts."):
                shape = tuple(dim.fixed_value for dim in type_.shape)
                weights[prefix + name] = (torch.randn(shape, generator=generator) / 32).bfloat16()
    save_file(weights, path)
    return root


def _decode_launches(bucket):
    # Compare stateful attention and expert work across the two package layouts.
    relevant = {"paged_sparse_index_select", "ragged_paged_attention", "gated_delta_net",
                "grouped_matmul", "moe_route", "quantized_matmul"}
    calls = bucket["metadata"]["codegen_package_plan"]["calls"]
    families = {call["call"]: call["family"] for call in calls}
    launches = Counter()
    for kernel in bucket["codegen"]["kernels"]:
        selected = tuple(families[call] for call in kernel["calls"] if families[call] in relevant)
        if selected:
            launches[(selected, kernel["program_kind"], tuple(kernel["grid"]), kernel["num_warps"])] += 1
    assert relevant <= {family for selected, *_ in launches for family in selected}
    return launches


def _check_decode_parity(output, manifest, standalone):
    decode = manifest["buckets"][0]
    baseline = json.loads((standalone / "artifact.json").read_text())
    decode_ir = output / decode["ir_path"]
    cli("verify", decode_ir, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    assert len(decode["codegen"]["kernels"]) <= len(baseline["codegen"]["kernels"])
    assert _decode_launches(decode) == _decode_launches(baseline)

    index = json.loads((output / manifest["shared_readonly"]["index"]).read_text())
    assert manifest["shared_readonly"]["nbytes"] == index["nbytes"]
    entries = index["entries"]
    assert len({entry["buffer"] for entry in entries}) == len(entries)
    assert len({entry["offset"] for entry in entries}) == len(entries)


@pytest.mark.full_model
def test_qwen4_dual_bucket_e2e_compile(hybrid_checkpoint, tmp_path, monkeypatch):
    for feature in (
        "ENABLE_PREFILL", "PACK_DENSE_INT8", "HYBRID_Q6K_Q8", "INT8_FP32_STREAMS", "FUSE_INT8_PROJECTIONS",
        "PREACTIVATE_NVFP4", "QSA_BF16_NORMS", "OVERLAP_GATHER", "SCREEN_INT8_HEAD", "BF16_RESIDUALS",
        "INT8_REUSE_ROWS", "SM120_DECODE_TUNING", "PREFILL_BF16_STREAMS",
    ):
        monkeypatch.setenv(f"FLAGMEGA_QWEN4_{feature}", "1")
    profile = tmp_path / "experts.prof"
    ranked = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    profile.write_bytes(struct.pack("<5I", 1, 2, 3, 6, len(ranked))
                        + b"".join(struct.pack("<HH", *slot) for slot in ranked))
    monkeypatch.setenv("FLAGMEGA_QWEN4_EXPERT_PROFILE", str(profile))
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT", "4")
    monkeypatch.setenv("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB", "15100")
    monkeypatch.setenv("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS", "24")
    monkeypatch.setenv("FLAGMEGA_HOST_Q8_CACHE_DIR", str(tmp_path / "host-q8-tables"))
    monkeypatch.delenv("FLAGMEGA_OPT_RDATA_CACHE_DIR", raising=False)
    cache = tmp_path / ".flagmega-rdata-cache"

    output = tmp_path / "artifact"
    cli("compile", "--model", hybrid_checkpoint, "--full-model", "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
        "--emit-executable", "--output", output, "--rdata-cache-dir", cache)
    cli("artifact", "verify", output)

    manifest = json.loads((output / "artifact.json").read_text())
    assert manifest["schema"] == "flagmega.artifact/v3"
    assert manifest["target"] == "nvidia-sm120"
    assert [(bucket["id"], bucket["ranges"]["tokens"], bucket["execution_mode"]) for bucket in manifest["buckets"]] == [
        ("decode", [1, 1], "cuda_graph"), ("prefill", [2, 2048], "eager_dynamic"),
    ]
    assert manifest["max_workspace_nbytes"] == max(bucket["workspace_nbytes"] for bucket in manifest["buckets"])
    assert manifest["shared_readonly"]["image"] == "assets/rdata.bin"
    staging = manifest["host_staging"]
    assert staging["token_embedding"]["encoding"] == "q8_0"
    assert [table["encoding"] for table in staging["tables"]] == ["q8_0"]
    for bucket in manifest["buckets"]:
        boundary = output / bucket["ir_path"]
        cli("verify", boundary, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
        templates = {entry["kernel"] for entry in bucket["codegen"]["kernel_template_specs"]}
        assert {"quantized_matmul", "moe_route", "grouped_matmul", "gated_delta_net",
                "paged_sparse_index_select", "ragged_paged_attention"} <= templates
        assert any(kernel.get("dynamic_grid_expressions") for kernel in bucket["codegen"]["kernels"]) == (
            bucket["id"] == "prefill"
        )
    standalone = tmp_path / "standalone"
    with monkeypatch.context() as env:
        env.setenv("FLAGMEGA_QWEN4_ENABLE_PREFILL", "0")
        cli("compile", "--model", hybrid_checkpoint, "--full-model", "--target", "nvidia-sm120",
            "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
            "--emit-executable", "--output", standalone, "--no-rdata-cache")
    cli("artifact", "verify", standalone)
    _check_decode_parity(output, manifest, standalone)
    cli("artifact", "refresh-codegen", output, "--target", "nvidia-sm120", "--codegen-backend", "triton")
    cli("artifact", "verify", output)
    refreshed = json.loads((output / "artifact.json").read_text())
    assert refreshed["host_staging"] == manifest["host_staging"]
    assert refreshed["shared_readonly"] == manifest["shared_readonly"]
    assert [bucket["semantic_hash"] for bucket in refreshed["buckets"]] == [
        bucket["semantic_hash"] for bucket in manifest["buckets"]
    ]


@pytest.mark.full_model
def test_qwen4_longctx_int8_pooled_union_e2e(hybrid_checkpoint, tmp_path, monkeypatch):
    for feature in (
        "ENABLE_PREFILL", "PACK_DENSE_INT8", "HYBRID_Q6K_Q8", "INT8_FP32_STREAMS", "FUSE_INT8_PROJECTIONS",
        "PREACTIVATE_NVFP4", "QSA_BF16_NORMS", "OVERLAP_GATHER", "SCREEN_INT8_HEAD", "BF16_RESIDUALS",
        "INT8_REUSE_ROWS", "SM120_DECODE_TUNING",
    ):
        monkeypatch.setenv(f"FLAGMEGA_QWEN4_{feature}", "1")
    profile = tmp_path / "experts.prof"
    ranked = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    profile.write_bytes(struct.pack("<5I", 1, 2, 3, 6, len(ranked))
                        + b"".join(struct.pack("<HH", *slot) for slot in ranked))
    monkeypatch.setenv("FLAGMEGA_QWEN4_EXPERT_PROFILE", str(profile))
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT", "4")
    monkeypatch.setenv("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB", "15100")
    monkeypatch.setenv("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS", "24")
    monkeypatch.setenv("FLAGMEGA_QWEN4_KV_QUANT", "int8_g64")
    monkeypatch.setenv("FLAGMEGA_QWEN4_MAX_CONTEXT", "8192")
    monkeypatch.setenv("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS", "2048")
    monkeypatch.setenv("FLAGMEGA_HOST_Q8_CACHE_DIR", str(tmp_path / "host-q8-tables"))
    monkeypatch.delenv("FLAGMEGA_OPT_RDATA_CACHE_DIR", raising=False)

    output = tmp_path / "longctx-artifact"
    cli("compile", "--model", hybrid_checkpoint, "--full-model", "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
        "--emit-executable", "--output", output, "--rdata-cache-dir", tmp_path / "rdata-cache")
    cli("artifact", "verify", output)

    manifest = json.loads((output / "artifact.json").read_text())
    assert manifest["schema"] == "flagmega.artifact/v3"
    from flagmega import ir
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    for bucket in manifest["buckets"]:
        path = output / bucket["ir_path"]
        cli("verify", path, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
        lowered = ir.load_module(path)
        paged = paged_attention_state_config_from_type(lowered.node_map["paged_state"].type)
        index = paged_attention_state_config_from_type(lowered.node_map["qsa_index_state"].type)
        assert paged.kv_quant == "int8_g64"
        assert index.pooled_ratio == 4
        assert paged.max_sequence_length >= 8192
        families = {entry["kernel"] for entry in bucket["codegen"]["kernel_template_specs"]}
        assert {"paged_sparse_index_select", "ragged_paged_attention"} <= families

    if torch.cuda.is_available():
        from flagmega.runtime import load

        rt = load(str(output), device="cuda:0")
        try:
            state = rt.create_state()
            logits, next_tok = rt.create_outputs()
            assert state.paged.kv_caches.shape[0] == 16
            assert state.paged.kv_caches.dtype == torch.uint8
            assert state.index.kv_caches.shape[2] == 1
            for plen in (32, 3072):
                rt.reset_state(state)
                prompt = torch.randint(0, 64, (plen,), dtype=torch.int64)
                rt.prefill_into(logits, next_tok, prompt, state)
                torch.cuda.synchronize()
                assert torch.isfinite(logits).all(), f"Non-finite logits at P={plen}"
                for _ in range(4):
                    step_in = next_tok.clone()
                    rt.run_into(logits, next_tok, step_in, state)
                    torch.cuda.synchronize()
                    assert torch.isfinite(logits).all(), f"Non-finite decode logits after P={plen}"
            assert state.paged.kv_caches.shape[0] >= 13
        finally:
            rt.close()


def test_speculative_shape_buckets_allow_short_prefill_without_changing_small_t(monkeypatch):
    from types import SimpleNamespace

    from flagmega.compiler.models.qwen4_moe.importer import Qwen4MoeImporter

    monkeypatch.setenv("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX", "2048")
    options = SimpleNamespace(dflash_verify=True, prefill_max_tokens=16384)
    metadata = Qwen4MoeImporter._build_shape_bucket_metadata(options)
    assert {item["id"]: item["ranges"]["tokens"] for item in metadata["buckets"]} == {
        "small_t": [1, 16], "prefill_short": [17, 2048], "prefill": [2049, 16384],
    }
    assert metadata["buckets"][0]["role"] == "speculative_verify"
    assert metadata["buckets"][0]["execution_mode"] == "cuda_graph"


@pytest.mark.parametrize("ple_boundary", [False, True])
def test_speculative_prefill_preserves_each_layers_routes(
    hybrid_checkpoint, monkeypatch, tmp_path, ple_boundary,
):
    from flagmega.compiler.models.qwen4_moe.importer import Qwen4MoeImporter, _Qwen4MoeGraph
    from flagmega.ir import emit_module, load_module, verify_module
    from flagmega.ir.core.graph_walk import function_nodes
    from flagmega.compiler.core.passes.core.shape_bucket import refine_shape_bucket

    for feature in ("HYBRID_Q6K_Q8", "PACK_DENSE_INT8", "INT8_FP32_STREAMS", "PREACTIVATE_NVFP4"):
        monkeypatch.setenv(f"FLAGMEGA_QWEN4_{feature}", "1")
    monkeypatch.delenv("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX", raising=False)
    importer = Qwen4MoeImporter(hybrid_checkpoint, enable_prefill=True)
    # The tiny checkpoint exercises the graph independently of the
    # production-only architecture and checkpoint size checks.
    importer.dflash_verify = True
    importer.dflash_taps = importer.layers
    if not ple_boundary:
        importer.ple_layers = ()
    original_head = _Qwen4MoeGraph._decode_head

    def small_fixture_head(graph, *args, **kwargs):
        graph._screen_head = False
        return original_head(graph, *args, **kwargs)

    monkeypatch.setattr(_Qwen4MoeGraph, "_decode_head", small_fixture_head)
    imported = importer.import_module()
    assert {item["id"]: tuple(item["ranges"]["tokens"])
            for item in imported.metadata["shape_bucket"]["buckets"]} == {
        "small_t": (1, 16), "prefill": (17, importer.prefill_max_tokens),
    }
    checkpoint = emit_module(imported, tmp_path / "spec-imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    for bucket in ("prefill", "small_t"):
        module = verify_module(refine_shape_bucket(imported, bucket=bucket))
        routes = [node for node in module.nodes if node.op == "nn.moe_route"]
        projections = [node for node in module.nodes if node.op == "nn.grouped_matmul"]
        mlp_calls = [
            node for node in module.nodes
            if node.op == "builtin.call" and node.attrs.get("callee") == "mlp_layer"
        ]
        assert len(routes) == 1 and len(mlp_calls) == len(importer.layers)
        assert len(projections) == 3
        for route in routes:
            indices, = [node for node in module.nodes if node.op == "builtin.get_item"
                        and node.inputs == (route.id,) and node.attrs["index"] == 0]
            routed = [node for node in projections if node.inputs[2] == indices.id]
            assert len(routed) == 3
            assert all(module.node_map[node.inputs[1]].type.encoding.name == "nvfp4" for node in routed)
            assert len({node.inputs[1] for node in routed}) == 3

        output = tmp_path / f"spec-{bucket}"
        cli("compile", "--input", checkpoint, "--bucket", bucket, "--target", "nvidia-sm120",
            "--placement", "x=1/b", "--stop-after", "rewrite-graph", "--output", output)
        boundary = output / "ir" / "final.py"
        cli("verify", boundary, "--expect-stage", "rewrite-graph", "--expect-dialect", "high_level")
        rewritten = load_module(boundary)
        assert sum(node.op == "nn.grouped_matmul" for node in rewritten.nodes) == len(projections)

    importer.dflash_verify = False
    importer.dflash_taps = ()
    decode = verify_module(refine_shape_bucket(importer.import_module(), bucket="decode"))
    assert sum(node.op == "nn.moe_route" for node in decode.nodes) == 1
    assert sum(
        node.op == "builtin.call" and node.attrs.get("callee") == "mlp_layer"
        for node in decode.nodes
    ) == len(importer.layers)
