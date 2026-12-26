# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.passes.core.shape_bucket import refine_shape_bucket
from tests.artifacts.test_multi_bucket_host_staged_expert_bank import enlarge_mini_experts
from tests.importer.test_qwen4_modelopt import fp8_ple, modelopt_checkpoint  # noqa: F401


@pytest.mark.usefixtures("fp8_ple")
def test_qwen4_default_import_retains_batch_one(modelopt_checkpoint, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACK_DENSE_INT8", "1")
    module = Qwen4MoeImporter(modelopt_checkpoint).import_module()
    assert "shape_bucket" not in module.metadata
    for name in ("input_ids", "ple_rows_0", "token_embedding_row"):
        assert module.node_map[name].type.shape[0] == ir.DimConst(1)
    assert any(node.op == "nn.grouped_matmul" for node in module.nodes)


@pytest.mark.parametrize("opt_in", ["env", "parameter", "buckets"])
def test_qwen4_dual_bucket_import(modelopt_checkpoint, monkeypatch, opt_in):  # noqa: F811
    from flagmega.importer.core.model import import_model
    from flagmega.importer.models.qwen4_moe.importer import QWEN4_BUCKETS

    enlarge_mini_experts(modelopt_checkpoint)
    if opt_in == "env":
        monkeypatch.setenv("FLAGMEGA_QWEN4_ENABLE_PREFILL", "1")
        source = import_model(str(modelopt_checkpoint))
    elif opt_in == "parameter":
        source = Qwen4MoeImporter(modelopt_checkpoint, enable_prefill=True).import_module()
    else:
        source = import_model(str(modelopt_checkpoint), buckets=QWEN4_BUCKETS)
    for name in ("input_ids", "ple_rows_0", "token_embedding_row"):
        assert source.node_map[name].type.shape[0] == ir.DimVar("tokens", 1, 2048)
    buckets = source.metadata["shape_bucket"]["buckets"]
    assert [bucket["execution_mode"] for bucket in buckets] == ["cuda_graph", "eager_dynamic"]
    assert [tuple(bucket["ranges"]["tokens"]) for bucket in buckets] == [(1, 1), (2, 2048)]
    decode = ir.verify_module(refine_shape_bucket(source, bucket="decode"))
    prefill = ir.verify_module(refine_shape_bucket(source, bucket="prefill"))
    assert decode.node_map["input_ids"].type.shape[0] == ir.DimConst(1)
    assert prefill.node_map["input_ids"].type.shape[0] == ir.DimVar("tokens", 2, 2048)
    last_streams = prefill.node_map["last_streams"]
    assert last_streams.op == "tensors.slice"
    assert "last_streams" not in decode.node_map
    assert decode.node_map[last_streams.inputs[0]].type == last_streams.type
    for key in ("host_staging_tables", "host_token_embedding"):
        assert decode.metadata[key] == prefill.metadata[key]
    for module, axis in ((decode, ir.DimConst(1)), (prefill, ir.DimVar("tokens", 2, 2048))):
        experts = [node for node in module.nodes if node.op == "nn.grouped_matmul"]
        assert experts and all(node.type.shape[0] == axis for node in experts)
