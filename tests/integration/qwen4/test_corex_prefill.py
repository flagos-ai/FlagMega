# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile-only test. Full attention and GDN widths, two layers, tiny vocab and expert count."""

import json

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from tests.integration.qwen4.gguf_fixture import write_shard


def build_wide(path):
    # Synthetic buffers exercise weight layout and packing only. Never score this fixture.
    meta = {
        "embedding_length": 2048, "block_count": 2, "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 256, "rope.dimension_count": 64, "ssm.inner_size": 4096, "ssm.state_size": 128,
        "ssm.group_count": 16, "ssm.time_step_rank": 32, "ssm.conv_kernel": 4, "expert_count": 8,
        "expert_used_count": 8, "expert_feed_forward_length": 512, "expert_shared_feed_forward_length": 512,
        "hyper_connection.count": 4, "hyper_connection.low_rank": 256, "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048, "attention.compress_ratios": [0, 4],
        "ple.layers": [0], "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": 4,
        "ple.eos_token_id": 0, "embedding_length_per_layer_input": 128, "ple.layer_multipliers": [3, 5, 7],
        "ple.head_offsets": list(range(0, 64, 4)), "ple.head_vocab_sizes": [4] * 16,
    }
    tensors = []

    def dense(name, *shape):
        tensors.append((name, np.zeros(shape, dtype="<f4"), None))

    def bf(name, n, k):
        tensors.append((name, np.zeros((n, k * 2), dtype="u1"), gguf.GGMLQuantizationType.BF16))

    def bank(name, *shape):
        storage = (*shape[:-1], shape[-1] // 32 * 18)
        tensors.append((name, np.zeros(storage, dtype="u1"), gguf.GGMLQuantizationType.Q4_0))

    bf("token_embd.weight", 256, 2048)
    bf("output.weight", 256, 2048)
    dense("output_hc_norm.weight", 8192)
    bf("output_hc_down.weight", 256, 8192)
    bf("output_hc_up.weight", 8192, 256)
    bf("per_layer_token_embd.weight", 64, 128)
    for idx in range(2):
        prefix = f"blk.{idx}."
        dense(prefix + "ffn_gate_inp.weight", 8, 2048)
        dense(prefix + "ffn_gate_inp_shexp.weight", 1, 2048)
        for proj in ("gate", "up", "down"):
            dims = (2048, 512) if proj == "down" else (512, 2048)
            bank(f"{prefix}ffn_{proj}_exps.weight", 8, *dims)
            bank(f"{prefix}ffn_{proj}_shexp.weight", *dims)
        for stage in ("attn", "ffn"):
            dense(f"{prefix}hc_{stage}_norm.weight", 8192)
            bf(f"{prefix}hc_{stage}_down_inject.weight", 260, 8192)
            bf(f"{prefix}hc_{stage}_up.weight", 8192, 256)
    bf("blk.0.attn_qkv_gate.weight", 12288, 2048)
    bf("blk.0.ssm_beta_alpha.weight", 64, 2048)
    tensors.append(("blk.0.ssm_a", np.full((32,), -2.0, dtype="<f4"), None))
    dense("blk.0.ssm_conv1d.weight", 8192, 4)
    dense("blk.0.ssm_dt.bias", 32)
    dense("blk.0.ssm_norm.weight", 128)
    bf("blk.0.ssm_out.weight", 2048, 4096)
    bf("blk.0.ple_key.weight", 8192, 2048)
    bf("blk.0.ple_value.weight", 2048, 2048)
    dense("blk.0.ple_conv1d.weight", 8192, 4)
    for name in ("key", "query", "conv"):
        dense(f"blk.0.ple_norm_{name}.weight", 8192)
    for proj, rows in (("q", 8192), ("k", 512), ("v", 512)):
        bf(f"blk.1.attn_{proj}.weight", rows, 2048)
    bf("blk.1.attn_output.weight", 2048, 4096)
    for proj, rows in (("q", 512), ("k", 128)):
        dense(f"blk.1.attn_{proj}_norm.weight", 256)
        dense(f"blk.1.indexer.{proj}_norm.weight", 128)
        bf(f"blk.1.indexer.{proj}_proj.weight", rows, 2048)
    write_shard(path, tensors, metadata=meta)


@pytest.fixture(scope="module")
def wide_gguf(tmp_path_factory):
    model = tmp_path_factory.mktemp("corex_wide") / "wide.gguf"
    build_wide(model)
    return model


@pytest.fixture(scope="module")
def rdata_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("corex_rdata_cache")


@pytest.mark.full_model
@pytest.mark.parametrize("owners", [1, 4])
def test_compile_corex_w4a16(wide_gguf, rdata_cache, tmp_path, capsys, owners):
    from flagmega import cli, ir
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    artifact = tmp_path / "compiled"
    assert cli.main(["compile", "--model", str(wide_gguf), "--full-model", "--buckets", "1,2-2048",
                     "--target", "iluvatar-bi-v150", "--placement", f"x={owners}/b",
                     "--emit-executable", "--rdata-cache-dir", str(rdata_cache),
                     "--output", str(artifact), "--json"]) == 0, capsys.readouterr()
    assert cli.main(["artifact", "verify", str(artifact), "--json"]) == 0, capsys.readouterr()
    manifest = json.loads((artifact / "artifact.json").read_text())
    assert [(b["id"], b["ranges"]["tokens"], b["execution_mode"]) for b in manifest["buckets"]] == [
        ("decode", [1, 1], "cuda_graph"), ("prefill", [2, 2048], "eager_dynamic"),
    ]
    assert manifest["shared_readonly"]
    assert manifest["host_staging"]["tables"][0]["host_dtype"] == "bfloat16"
    for bucket in manifest["buckets"]:
        boundary = artifact / bucket["ir_path"]
        assert cli.main(["verify", str(boundary), "--expect-stage", "bufferized_tir",
                         "--expect-dialect", "bufferized_tir", "--json"]) == 0, capsys.readouterr()
        module = ir.load_module(boundary)
        recipes = [TaskLaunchRecipe.from_data(kernel["launch_recipe"])
                   for kernel in bucket["codegen"]["kernels"] if "launch_recipe" in kernel]
        assert recipes
        if bucket["id"] == "prefill":
            dynamic = [recipe.task_count for recipe in recipes if isinstance(recipe.task_count, ir.Dimension)]
            assert any(task.minimum < task.maximum for task in dynamic)
        for record in bucket["codegen"]["program_sources"]:
            source = (artifact / record["source"]).read_text()
            compile(source, record["symbol"], "exec")
            assert "tl.inline_asm_elementwise" not in source
        families = {call["family"] for call in module.metadata["codegen_package_plan"]["calls"]}
        assert {"gated_delta_net", "paged_sparse_index_select", "ragged_paged_attention"} <= families
