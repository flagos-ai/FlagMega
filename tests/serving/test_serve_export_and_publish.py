# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for minimal serve-only binary artifact verification and Hub publishing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact
from flagmega.errors import ArtifactError
from flagmega.runtime.backends.triton.precompiled_cubins import (
    CUBIN_BLOB_NAME,
    CUBIN_MANIFEST_NAME,
    PRECOMPILED_CUBIN_SCHEMA,
    canonical_function_offset_sha256,
)
from flagmega.serving.publish import publish_artifact_to_hub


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


def test_verify_serve_artifact_accepts_valid_and_rejects_tampered(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    manifest, ir_proxy, package = verify_serve_artifact(art, verify_payloads=True)
    assert manifest["schema"] == SERVE_ARTIFACT_SCHEMA
    assert ir_proxy.is_serve_artifact is True
    assert ir_proxy.metadata["vocab_size"] == 32
    assert package is None

    # Corrupt a byte in assets/rdata.bin -> must fail SHA-256 check.
    rdata = art / "assets" / "rdata.bin"
    raw = bytearray(rdata.read_bytes())
    raw[0] ^= 0xFF
    rdata.write_bytes(bytes(raw))
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        verify_serve_artifact(art, verify_payloads=True)


def test_publish_dry_run_on_minimal_serve_artifact(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    res = publish_artifact_to_hub(
        art,
        repo_id="FlagRelease/TestModel",
        hardware="nvidia-rtx5060ti",
        quantization="nvfp4",
        private=True,
        dry_run=True,
    )
    assert res.dry_run is True
    assert res.private is True
    assert res.branch == "nvidia-rtx5060ti-nvfp4"
    assert res.export.file_count == 4  # artifact.json, rdata.bin, kernels.bin, cubins/manifest.json


def test_publish_rejects_hardware_target_mismatch(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    with pytest.raises(ArtifactError, match="does not match --hardware"):
        publish_artifact_to_hub(
            art,
            repo_id="FlagRelease/TestModel",
            hardware="nvidia-h100",
            quantization="nvfp4",
            dry_run=True,
        )


def test_verify_and_publish_cpp_multi_program_serve_bundle(tmp_path):
    from flagmega.artifacts.reader import VerifiedCppProgramBundle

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
            "metadata": {"vocab_size": 32, "tokens_per_call": tokens},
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
    (root / "artifact.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    verified_manifest, decode_ir, bundle = verify_serve_artifact(root, verify_payloads=True)
    assert verified_manifest["codegen_backend"] == "cpp"
    assert decode_ir.metadata["vocab_size"] == 32
    assert isinstance(bundle, VerifiedCppProgramBundle)
    assert [p.tokens for p in bundle.programs] == [1, 4096]

    res = publish_artifact_to_hub(
        root,
        repo_id="FlagRelease/Qwen4-35B-A3B-FlagMega",
        hardware="amd-ryzen-ai-max-395",
        quantization="int4-gs32",
        private=True,
        dry_run=True,
    )
    assert res.dry_run is True
    assert res.branch == "amd-ryzen-ai-max-395-int4-gs32"
    assert res.hardware == "amd-ryzen-ai-max-395"
    assert res.target == "amd-gfx1151"
    assert res.export.file_count == 6

    # verify_artifact_directory with strict_full_verify=False must still validate serve-artifact files.
    from flagmega.serving.hub import _TOKENIZER_FILENAMES, verify_artifact_directory
    from flagmega.serving.publish import _TOKENIZER_FILES

    # Hub tokenizer downloads must preserve every file publish bundles (including ONNX genai_config.json).
    assert set(_TOKENIZER_FILES).issubset(_TOKENIZER_FILENAMES)
    assert "genai_config.json" in _TOKENIZER_FILENAMES

    # CLI `flagmega artifact verify <serve-bundle> --json` must work cleanly on serve artifacts.
    from flagmega import cli as flagmega_cli

    assert flagmega_cli.main(["artifact", "verify", str(root), "--json"]) == 0

    verified_fast = verify_artifact_directory(root, strict_full_verify=False)
    assert verified_fast["schema"] == SERVE_ARTIFACT_SCHEMA
    (root / "programs" / "s4096" / "libflagmega_generated.so").unlink()
    with pytest.raises(ArtifactError, match="Missing serve artifact file"):
        verify_artifact_directory(root, strict_full_verify=False)


def test_cli_artifact_verify_accepts_triton_serve_artifact(tmp_path):
    from flagmega import cli as flagmega_cli

    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    assert flagmega_cli.main(["artifact", "verify", str(art), "--json"]) == 0


def test_serve_export_rejects_overlapping_paths_and_preserves_existing_dst_on_failure(tmp_path):
    from flagmega.artifacts.serve_package import extend_cpp_serve_bundle, write_serve_artifact

    src = tmp_path / "src-art"
    src.mkdir()
    prefill = tmp_path / "prefill-art"
    prefill.mkdir()
    existing_dst = tmp_path / "existing-dst"
    existing_dst.mkdir()
    sentinel = existing_dst / "keep.txt"
    sentinel.write_text("preserved", encoding="utf-8")

    # Reject dst == src, dst inside src, src inside dst, and dst overlapping extra_cpp_programs.
    for bad_dst in (src, src / "nested", tmp_path, prefill, prefill / "nested"):
        with pytest.raises(ArtifactError, match="must not overlap"):
            write_serve_artifact(
                src,
                bad_dst,
                source_manifest={"codegen_backend": "cpp", "target": "amd-gfx1151"},
                anchor_module=object(),
                multi_bucket_package=None,
                bucket_runtime_facts={},
                artifact_semantic_hash="0" * 64,
                extra_cpp_programs=[("s256", prefill, {}, object(), {})],
            )

    # Reject overlapping paths in extend_cpp_serve_bundle too.
    with pytest.raises(ArtifactError, match="must not overlap"):
        extend_cpp_serve_bundle(
            src,
            src / "sub",
            existing_manifest={"schema": SERVE_ARTIFACT_SCHEMA, "codegen_backend": "cpp"},
            extra_cpp_programs=[("s256", prefill, {}, object(), {})],
        )

    # A failing write_serve_artifact must NOT delete an existing output directory.
    with pytest.raises(ArtifactError):
        write_serve_artifact(
            src,
            existing_dst,
            source_manifest={
                "codegen_backend": "triton",
                "target": "nvidia-sm120",
                "semantic_hash": "a" * 64,
                "codegen": {},
            },
            anchor_module=object(),
            multi_bucket_package=None,
            bucket_runtime_facts={},
            artifact_semantic_hash="0" * 64,
        )
    assert sentinel.read_text(encoding="utf-8") == "preserved"
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]
