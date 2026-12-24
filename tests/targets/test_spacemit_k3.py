# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from flagmega import ir
from flagmega.artifacts import verify_artifact, write_artifact, write_multi_bucket_artifact
from flagmega.artifacts.rdata import RDATA_EXTERNAL_DIGEST_KIND, RDATA_EXTERNAL_SCHEMA, verify_rdata
from flagmega.cli import main
from flagmega.errors import ArtifactError, CodegenError, ImporterError
from flagmega.importer.core.checkpoint import ExternalGGUFCheckpoint, checkpoint_from_path
from flagmega.io.checkpoint_storage import ExternalGgufStorage
from flagmega.optimize import jobs, profile, task
from flagmega.targets import SpacemitK3Target, get_target
from tests.artifacts.test_multi_bucket_artifact_v3 import HIDDEN, VOCAB, imported_model
from tests.optimize.conftest import task_document


def _manifest(root, tensors, *, metadata=None):
    root.mkdir(exist_ok=True)
    shard = root / "test.gguf"
    manifest = root / "test.gguf-manifest.json"
    manifest.write_text(json.dumps({
        "schema": "flagmega.gguf-external-manifest/v1",
        "checkpoint_root": str(root),
        "shards": [{
            "file": shard.name, "remote_path": str(shard), "nbytes": 4096, "sha256": "a" * 64,
            "kv_metadata": metadata or {}, "tensors": tensors,
        }],
    }))
    return manifest, shard


def _tensor(name, encoding, shape, storage, offset, nbytes):
    return {
        "name": name, "ggml_type": encoding, "shape": shape, "physical_shape": storage,
        "data_offset": offset, "nbytes": nbytes,
    }


def test_spacemit_k3_target():
    target = get_target("spacemit-k3")
    assert isinstance(target, SpacemitK3Target)
    assert target.capability.features == frozenset({"rvv", "ime2"})
    assert target.machine.bufferization_options().memory_spaces[0].granularity == 64
    assert target.options.placements == (ir.Placement((1,), "x", "b"),)
    with pytest.raises(CodegenError, match="C\\+\\+"):
        SpacemitK3Target(codegen_backend="triton")


def test_external_gguf_storage_and_typed_checkpoint(tmp_path):
    manifest, shard = _manifest(tmp_path, [
        _tensor("token_embd.weight", "Q8_0", [4, 32], [4, 34], 128, 136),
    ], metadata={
        "general.architecture": "qwen3", "qwen3.embedding_length": 32,
        "qwen3.block_count": 1, "qwen3.feed_forward_length": 64,
        "qwen3.attention.head_count": 4, "qwen3.attention.head_count_kv": 2,
        "qwen3.attention.key_length": 8, "qwen3.context_length": 128,
    })
    raw = ExternalGgufStorage(manifest)
    assert raw.keys == ("token_embd.weight",)
    checkpoint = checkpoint_from_path(manifest)
    assert isinstance(checkpoint, ExternalGGUFCheckpoint)
    key = "model.embed_tokens.weight"
    assert checkpoint.tensor_info(key).physical_shape == (4, 34)
    assert checkpoint.quantization_of(key) == "Q8_0"
    assert checkpoint.external_tensor_source(key) == {
        "shard_index": 0, "remote_path": str(shard), "sha256": "a" * 64,
        "data_offset": 128, "nbytes": 136, "ggml_type": "Q8_0", "transform": "identity",
    }
    assert checkpoint.tensor_byte_range(key).offset == 128
    assert checkpoint.source_file_digest(shard) == "a" * 64
    assert checkpoint.cache_identity([key]) == raw.cache_identity(raw.keys)
    with pytest.raises(ImporterError, match="unavailable locally"):
        checkpoint.load_tensor(key)
    document = json.loads(manifest.read_text())
    document["shards"][0]["tensors"][0]["data_offset"] = 4090
    manifest.write_text(json.dumps(document))
    with pytest.raises(ImporterError, match="Invalid or duplicate external GGUF tensor"):
        ExternalGgufStorage(manifest)


def test_external_rdata_artifact(tmp_path):
    manifest, shard = _manifest(tmp_path, [_tensor("bias", "F32", [1, 4], [1, 4], 128, 16)])
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("float32", (1, 4))
    value = builder.var("x", tensor, id="x")
    bias = builder.weight("bias", tensor, id="bias", key="bias", source=shard.name)
    result = builder.call("math.add", (value, bias), tensor, id="y")
    builder.function("main", (value,), (result,))
    imported = ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")
    staged = tmp_path / "staged"
    assert main(["compile", "--input", str(imported), "--target", "spacemit-k3", "--stop-after", "bufferize",
                 "--output", str(staged), "--json"]) == 0
    module = ir.load_module(staged / "ir" / "final.py")
    artifact = write_artifact(module, tmp_path / "artifact", target="spacemit-k3", codegen_backend="cpp",
                              checkpoint=ExternalGgufStorage(manifest), external_readonly=True)
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    assets = artifact / "assets"
    path = assets / "rdata.index.json"
    index = verify_rdata(assets, module=module)
    assert index["schema"] == RDATA_EXTERNAL_SCHEMA
    assert index["digest_kind"] == RDATA_EXTERNAL_DIGEST_KIND
    assert index["entries"][0]["tensor_offset"] == 128
    assert not (assets / "rdata.bin").exists()

    for field, value in (("transform", "unknown"), ("tensor_offset", 4096), ("tensor_nbytes", 1)):
        tampered = {**index, "entries": [{**index["entries"][0], field: value}]}
        path.write_text(json.dumps(tampered))
        with pytest.raises(ArtifactError, match="external rdata"):
            verify_rdata(assets, module=module)
    tampered = {**index, "external_sources": [{**index["external_sources"][0], "sha256": "g" * 64}]}
    path.write_text(json.dumps(tampered))
    with pytest.raises(ArtifactError, match="Invalid external rdata source"):
        verify_rdata(assets, module=module)
    path.write_text(json.dumps(index))
    shard.write_bytes(bytes(4096))
    assert verify_rdata(assets, module=module) == index
    shard.write_bytes(b"x")
    with pytest.raises(ArtifactError, match="wrong size"):
        verify_rdata(assets, module=module)


def test_multi_bucket_external_rdata(tmp_path):
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    model = imported_model()
    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile_buckets(model)
    tensors = []
    offset = 128
    for key, shape in (("embedding", [VOCAB, HIDDEN]), ("scale", [HIDDEN]), ("weight", [HIDDEN, HIDDEN])):
        nbytes = 2 * HIDDEN * (shape[0] if len(shape) == 2 else 1)
        tensors.append(_tensor(key, "BF16", shape, shape, offset, nbytes))
        offset += nbytes
    manifest, _ = _manifest(tmp_path, tensors)
    data = json.loads(manifest.read_text())
    data["shards"][0]["nbytes"] = offset
    manifest.write_text(json.dumps(data))
    artifact = write_multi_bucket_artifact(
        compiled, tmp_path / "multi", target="nvidia-sm120", checkpoint=ExternalGgufStorage(manifest),
        external_readonly=True,
    )
    descriptor, _ = verify_artifact(artifact)
    assert descriptor["shared_readonly"]["digest_kind"] == RDATA_EXTERNAL_DIGEST_KIND
    assert not list(artifact.rglob("rdata.bin"))
    assert len(list(artifact.rglob("rdata.index.json"))) == 1


def test_spacemit_vendor_and_remote_capture(tmp_path, monkeypatch):
    manifest = task_document(device={"vendor": "spacemit", "model": "SpacemiT K3"})
    assert task.validate_task(manifest) == manifest
    monkeypatch.setattr(jobs, "task_device", lambda root: manifest["device"])
    with pytest.raises(profile.StateError, match="remote board harness"):
        profile.capture_device(None, work_dir=tmp_path)


def test_external_host_rows_read_only_requested_ranges(tmp_path, monkeypatch):
    import os
    import struct

    import torch

    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable, ExternalHostTokenEmbedding

    shard = tmp_path / "rows.gguf"
    iq4 = struct.pack("<e", 1) + bytes(16)
    q8 = struct.pack("<e", 2) + bytes([3] * 32)
    shard.write_bytes(bytes(128) + iq4 + q8)
    reads = []
    pread = os.pread

    def recorded_pread(fd, nbytes, offset):
        reads.append((nbytes, offset))
        return pread(fd, nbytes, offset)

    monkeypatch.setattr(os, "pread", recorded_pread)
    ple = ArtifactHostLookupTable(
        (shard,), {"shards": [{"source": 0, "offset": 128, "nbytes": 18, "row_end": 1}],
                   "row_bytes": 18, "host_dtype": "float32", "host_shape": [1, 32],
                   "multipliers": [3, 5], "sizes": [1], "offsets": [0],
                   "encoding": "gguf", "ggml_type": "IQ4_NL"},
        eos=0, heads_per_ngram=1, external=True,
    )
    embedding = ExternalHostTokenEmbedding(shard, {"host_shape": [1, 32], "host_dtype": "float32",
                                                   "padding_idx": None, "offset": 146, "row_bytes": 34, "nbytes": 34})
    rows = torch.empty((2, 32))
    try:
        ple.gather_batch_into(torch.tensor([0, 1]), [0], rows)
        assert torch.equal(rows, torch.full_like(rows, -127))
        embedding.gather_batch_into(torch.tensor([0, 0]), [0], rows)
        assert torch.equal(rows, torch.full_like(rows, 6))
        assert reads == [(18, 128), (34, 146), (34, 146)]
    finally:
        embedding.close()
        ple.close()


def test_routed_banks_keep_token_routes_separate():
    import torch

    from flagmega.evaluator import DictWeightResolver, TorchEvaluator

    class Routed(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8)
            value = self.input("value", ir.tensor_type("float32", (tokens, 32)))
            ids = self.input("ids", ir.tensor_type("int32", (tokens, 1)))
            scores = self.input("scores", ir.tensor_type("float32", (tokens, 1)))
            gate = self.input("gate", ir.tensor_type("uint8", (2, 32, 34)))
            down = self.input("down", ir.tensor_type("uint8", (2, 1, 34)))
            hidden = ir.F.nn.routed_bank_gate_up(value, ids, gate, gate, weight_encoding="Q8_0",
                                                activation_quantization="none")
            result = ir.F.nn.routed_bank_down(hidden, ids, down, scores, weight_encoding="Q8_0",
                                             activation_quantization="none")
            self.function("main", (value, ids, scores, gate, down), (result,))

    bank = torch.ones((2, 32, 34), dtype=torch.uint8)
    bank[1, :, 2:] = 2
    bank[:, :, :2] = torch.tensor([1 / 32], dtype=torch.float16).view(torch.uint8)
    module = ir.verify_module(Routed(dialect="high_level", stage="imported", entry="main").build())
    result, = TorchEvaluator(DictWeightResolver({})).run(module, {
        "value": torch.tensor([[1.0] * 32, [2.0] * 32]),
        "ids": torch.tensor([[0], [1]], dtype=torch.int32), "scores": torch.tensor([[1.0], [0.5]]),
        "gate": bank, "down": bank[:, :1].contiguous(),
    })
    expected = torch.nn.functional.silu(torch.tensor([[1.0], [4.0]])) * torch.tensor([[1.0], [4.0]])
    torch.testing.assert_close(result, expected)
