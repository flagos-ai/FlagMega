# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for minimal serve-only binary artifact verification and Hub publishing."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from flagmega.artifacts import serve as serve_package
from flagmega.artifacts.serve import SERVE_ARTIFACT_SCHEMA
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
from flagmega.runtime.backends.triton.precompiled import (
    CUBIN_BLOB_NAME,
    CUBIN_MANIFEST_NAME,
    PRECOMPILED_CUBIN_SCHEMA,
    canonical_function_offset_sha256,
)


def _create_minimal_serve_artifact(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rdata = b"\x01\x02\x03\x04" * 64
    (root / "assets").mkdir(parents=True, exist_ok=True)
    rdata_path = root / "assets" / "rdata.bin"
    rdata_path.write_bytes(rdata)

    cubin_bytes = b"\x7fELFFAKECUBIN"
    meta_bytes = json.dumps({"name": "flagmega_main_program_0", "num_warps": 4, "shared": 0}).encode("utf-8")
    blob_bytes = cubin_bytes + meta_bytes
    cubins_dir = root / "assets" / "cubins"
    cubins_dir.mkdir(parents=True, exist_ok=True)
    blob_path = cubins_dir / CUBIN_BLOB_NAME
    blob_path.write_bytes(blob_bytes)

    root_hash = "a" * 64
    bucket_hash = "b" * 64
    cubin_manifest = {
        "schema": PRECOMPILED_CUBIN_SCHEMA,
        "artifact_semantic_hash": root_hash,
        "direct_launch": True,
        "blob": CUBIN_BLOB_NAME,
        "blob_nbytes": len(blob_bytes),
        "blob_sha256": hashlib.sha256(blob_bytes).hexdigest(),
        "count": 1,
        "buckets": {
            bucket_hash: {
                "launch_contract_sha256": "c" * 64,
                "function_offset_tables_sha256": canonical_function_offset_sha256(()),
                "kernel_arg_names": {"flagmega_main_program_0": ["x", "y"]},
                "cold_stages": {},
            }
        },
        "direct_index": {},
        "entries": {},
    }
    cubin_manifest_path = cubins_dir / CUBIN_MANIFEST_NAME
    cubin_manifest_bytes = json.dumps(cubin_manifest, sort_keys=True).encode("utf-8")
    cubin_manifest_path.write_bytes(cubin_manifest_bytes)

    serve_ir = {
        "entry": "main",
        "semantic_hash": bucket_hash,
        "dialect": "tir",
        "stage": "bufferized_tir",
        "metadata": {"vocab_size": 32},
        "function_map": {"main": {"parameters": ["p0"], "outputs": ["o0"]}},
        "node_map": {
            "p0": {
                "op": "core.parameter",
                "type": {"kind": "tensor", "dtype": "int32", "shape": [{"kind": "fixed", "value": 1}], "layout": {}},
                "attrs": {"name": "input_ids"},
            },
            "o0": {
                "op": "core.output",
                "type": {
                    "kind": "tensor",
                    "dtype": "float32",
                    "shape": [{"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 32}],
                    "layout": {},
                },
                "attrs": {"name": "logits"},
            },
        },
    }
    serve_plan = {
        "alignment": 256,
        "default_workspace": "workspace",
        "function_map": {"main": {"parameters": [["p0", ["b0"]]], "outputs": [["o0", ["b1"]]]}},
        "memory_space_map": {
            "workspace": {"kind": "global", "allocation_scope": "function", "supports_lifetime_reuse": True}
        },
        "zeroed_views": {},
    }
    manifest = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": "nvidia-sm120",
        "codegen_backend": "triton",
        "artifact_semantic_hash": root_hash,
        "semantic_hash": bucket_hash,
        "launch_contract_sha256": "c" * 64,
        "shared_readonly": {
            "dense_image": "assets/rdata.bin",
            "segment_nbytes": len(rdata),
            "nbytes": len(rdata),
            "sha256": hashlib.sha256(rdata).hexdigest(),
        },
        "files": {
            "assets/rdata.bin": {"nbytes": len(rdata), "sha256": hashlib.sha256(rdata).hexdigest()},
            "assets/cubins/kernels.bin": {"nbytes": len(blob_bytes), "sha256": hashlib.sha256(blob_bytes).hexdigest()},
            "assets/cubins/manifest.json": {
                "nbytes": len(cubin_manifest_bytes),
                "sha256": hashlib.sha256(cubin_manifest_bytes).hexdigest(),
            },
        },
        "codegen": {
            "kind": "triton_tir_call_graph",
            "symbol": "flagmega_main_program_0",
            "num_warps": 4,
            "runtime_binding": {"signature": ["x", "y"], "pools": [], "arguments": []},
        },
        "serve_ir": serve_ir,
        "serve_plan": serve_plan,
    }
    (root / "artifact.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    return root

@pytest.fixture
def exported_nvfp4_bank(tmp_path, monkeypatch):
    source = _create_minimal_serve_artifact(tmp_path / "source")
    manifest = json.loads((source / "artifact.json").read_text())
    bank = nvfp4_bank(NVFP4ExpertLayout(1, 256, 8, 2048, 512, 24))
    metadata = {"expert_bank": bank.to_data()}
    anchor = SimpleNamespace(metadata=metadata)
    ir = {**manifest["serve_ir"], "metadata": metadata}
    from flagmega.artifacts.serve import pack

    monkeypatch.setattr(pack, "_extract_serve_ir_and_plan",
                        lambda module, **kwargs: (ir, manifest["serve_plan"]))
    cold_path = "assets/expert-bank/cold.bin"
    (source / cold_path).parent.mkdir()
    (source / cold_path).write_bytes(b"cold fixture")
    output = tmp_path / "export"
    serve_package.write_serve_artifact(
        source, output,
        source_manifest={
            "target": manifest["target"], "semantic_hash": manifest["semantic_hash"], "codegen": manifest["codegen"],
            "expert_bank": {"cold_bytes": bank.cold_bytes, "roots": {"cold_mapped_base": {"path": cold_path}}},
        },
        anchor_module=anchor, multi_bucket_package=None, bucket_runtime_facts={},
        artifact_semantic_hash=manifest["artifact_semantic_hash"],
    )
    return output

def _add_host_embedding(manifest, root):
    path = "assets/embedding.bin"
    blob = bytes(32 * 2)
    (root / path).write_bytes(blob)
    manifest["files"][path] = {"nbytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    manifest["host_staging"] = {
        "schema": "flagmega.host-staging/v1", "vocab_size": 32, "eos_token_id": 0,
        "ngram_size": 2, "ngram_heads": 1, "heads_per_ngram": 1,
        "sources": [{"path": path, **manifest["files"][path]}], "tables": [],
        "token_embedding": {
            "source": 0, "offset": 0, "nbytes": len(blob), "rows_parameter_index": 4,
            "host_shape": [1, 1], "padding_idx": None,
        },
    }
    for program in manifest["programs"]:
        ir = program["serve_ir"]
        tokens = program["tokens"]
        ir["metadata"].update(rollback_slots=0, host_token_embedding={"width": 1, "padding_idx": None})
        entry = ir["function_map"]["main"]
        nodes = ir["node_map"]
        while len(entry["parameters"]) < 4:
            name = f"state_{len(entry['parameters'])}"
            nodes[name] = {**nodes[entry["parameters"][0]], "attrs": {"name": name}}
            entry["parameters"].append(name)
        if "token_embedding_row" not in entry["parameters"]:
            entry["parameters"].append("token_embedding_row")
        nodes["token_embedding_row"] = {
            "op": "core.parameter", "attrs": {"name": "token_embedding_row"},
            "type": {"kind": "tensor", "dtype": "bfloat16", "layout": {},
                     "shape": [{"kind": "fixed", "value": value} for value in (tokens, 1)]},
        }
        entry["outputs"] = ["o0", *entry["parameters"][:4]]
        if tokens > 1:
            entry["outputs"].append("token_embedding_row")

@pytest.fixture
def cpp_serve_bundle(tmp_path):
    """Create a bundle with small payloads and ELF placeholders for packaging tests."""
    root = tmp_path / "amd-cpp-bundle"
    (root / "assets").mkdir(parents=True)
    (root / "programs" / "s1").mkdir(parents=True)
    (root / "programs" / "s4096").mkdir(parents=True)

    leading = b"\xAA" * 1024
    tail_s1 = b"\x11" * 128
    tail_s4096 = b"\x22" * 256
    so_s1 = b"\x7fELF_S1"
    so_s4096 = b"\x7fELF_S4096"

    file_blobs = {
        "assets/rdata_leading.bin": leading,
        "programs/s1/rdata_tail.bin": tail_s1,
        "programs/s1/libflagmega_generated.so": so_s1,
        "programs/s4096/rdata_tail.bin": tail_s4096,
        "programs/s4096/libflagmega_generated.so": so_s4096,
    }
    files_table = {}
    for rel, data in file_blobs.items():
        (root / rel).write_bytes(data)
        files_table[rel] = {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def _prog(pid, tokens, tail_rel, lib_rel, tail_bytes):
        serve_ir = {
            "entry": "main",
            "semantic_hash": pid * 16,
            "dialect": "tir",
            "stage": "bufferized_tir",
            "metadata": {"vocab_size": 32, "tokens_per_call": tokens, "ple_layer_ids": [1]},
            "function_map": {"main": {"parameters": ["p0"], "outputs": ["o0"]}},
            "node_map": {
                "p0": {
                    "op": "core.parameter",
                    "type": {"kind": "tensor", "dtype": "int32", "shape": [{"kind": "fixed", "value": tokens}], "layout": {}},
                    "attrs": {"name": "input_ids"},
                },
                "o0": {
                    "op": "core.output",
                    "type": {
                        "kind": "tensor",
                        "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 32}],
                        "layout": {},
                    },
                    "attrs": {"name": "logits"},
                },
            },
        }
        serve_plan = {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {"main": {"parameters": [["p0", ["b0"]]], "outputs": [["o0", ["b1"]]]}},
            "memory_space_map": {
                "workspace": {"kind": "global", "allocation_scope": "function", "supports_lifetime_reuse": True}
            },
            "zeroed_views": {},
        }
        return {
            "id": pid,
            "tokens": tokens,
            "semantic_hash": hashlib.sha256(pid.encode()).hexdigest(),
            "launch_contract_sha256": "d" * 64,
            "target": "amd-gfx1151",
            "status": "executable",
            "codegen_backend": "cpp",
            "rdata": {
                "leading_image": "assets/rdata_leading.bin",
                "leading_nbytes": len(leading),
                "leading_sha256": files_table["assets/rdata_leading.bin"]["sha256"],
                "tail_image": tail_rel,
                "tail_nbytes": len(tail_bytes),
                "tail_sha256": files_table[tail_rel]["sha256"],
                "segment_nbytes": len(leading) + len(tail_bytes),
                "nbytes": len(leading) + len(tail_bytes),
            },
            "codegen": {
                "kind": "tir_call_graph_cpp/v1",
                "library": lib_rel,
                "library_sha256": files_table[lib_rel]["sha256"],
                "source_sha256": "e" * 64,
                "num_warps": 4,
                "runtime_binding": {"signature": ["x", "y"], "pools": [], "arguments": []},
            },
            "serve_ir": serve_ir,
            "serve_plan": serve_plan,
        }

    p1 = _prog("s1", 1, "programs/s1/rdata_tail.bin", "programs/s1/libflagmega_generated.so", tail_s1)
    p4096 = _prog("s4096", 4096, "programs/s4096/rdata_tail.bin", "programs/s4096/libflagmega_generated.so", tail_s4096)
    manifest = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": "amd-gfx1151",
        "codegen_backend": "cpp",
        "artifact_semantic_hash": p1["semantic_hash"],
        "decode_program_id": "s1",
        "shared_leading_rdata": {
            "path": "assets/rdata_leading.bin",
            "nbytes": len(leading),
            "sha256": files_table["assets/rdata_leading.bin"]["sha256"],
        },
        "shared_readonly": {
            "leading_image": "assets/rdata_leading.bin",
            "nbytes": len(leading) + len(tail_s1) + len(tail_s4096),
            "leading_nbytes": len(leading),
            "sha256": files_table["assets/rdata_leading.bin"]["sha256"],
        },
        "files": files_table,
        "programs": [p1, p4096],
        "semantic_hash": p1["semantic_hash"],
        "launch_contract_sha256": p1["launch_contract_sha256"],
        "codegen": p1["codegen"],
        "serve_ir": p1["serve_ir"],
        "serve_plan": p1["serve_plan"],
    }
    return root, manifest
