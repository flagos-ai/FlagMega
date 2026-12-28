# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cpp export regression coverage."""

from __future__ import annotations
import hashlib
import json
import pytest
from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact
from flagmega.errors import ArtifactError
from flagmega.serving.registry.tests.test_serve_export_and_publish import _add_host_embedding


def test_cpp_bundle_verifier_rejects_state_context_and_rdata_mismatches(tmp_path):
    """Negative tests built from otherwise valid decode/prefill entries."""
    root = tmp_path / "amd-cpp-bundle"
    (root / "assets").mkdir(parents=True)
    (root / "programs" / "s1").mkdir(parents=True)
    (root / "programs" / "s256").mkdir(parents=True)

    leading = b"\xAA" * 1024
    tail_s1 = b"\x11" * 128
    tail_s256 = b"\x22" * 256
    so_s1 = b"\x7fELF_S1"
    so_s256 = b"\x7fELF_S256"
    file_blobs = {
        "assets/rdata_leading.bin": leading,
        "programs/s1/rdata_tail.bin": tail_s1,
        "programs/s1/libflagmega_generated.so": so_s1,
        "programs/s256/rdata_tail.bin": tail_s256,
        "programs/s256/libflagmega_generated.so": so_s256,
    }
    files_table = {}
    for rel, data in file_blobs.items():
        (root / rel).write_bytes(data)
        files_table[rel] = {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def _make_prog(
        pid: str,
        tokens: int,
        tail_rel: str,
        lib_rel: str,
        tail_bytes: bytes,
        *,
        ctx_len: int = 32768,
        kv_pages: int = 1024,
        ple_hist_rows: int = 9,
        seg_override: int | None = None,
        with_host_staging_meta: bool = False,
    ):
        seg_nbytes = (len(leading) + len(tail_bytes)) if seg_override is None else seg_override
        meta: dict[str, object] = {
            "vocab_size": 32,
            "context_length": ctx_len,
            "tokens_per_call": tokens,
        }
        if with_host_staging_meta:
            meta["host_staging_tables"] = [{"name": "engram", "rows": 64}]
        serve_ir = {
            "entry": "main",
            "semantic_hash": hashlib.sha256(pid.encode()).hexdigest(),
            "dialect": "tir",
            "stage": "bufferized_tir",
            "metadata": meta,
            "function_map": {
                "main": {
                    "parameters": ["input_ids", "paged_state", "ple_rows_1", "ple_history_1"],
                    "outputs": ["o0"],
                }
            },
            "node_map": {
                "input_ids": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "tensor", "dtype": "int32",
                        "shape": [{"kind": "fixed", "value": tokens}], "layout": {},
                    },
                    "attrs": {"name": "input_ids"},
                },
                "paged_state": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "ref",
                        "name": "paged_attention_kv_cache",
                        "fields": [{
                            "name": "k_cache",
                            "type": {
                                "kind": "tensor", "dtype": "float16",
                                "shape": [{"kind": "fixed", "value": kv_pages}, {"kind": "fixed", "value": 32}],
                                "layout": {},
                            },
                        }],
                        "parameters": {"max_sequence_length": [ctx_len]},
                    },
                    "attrs": {"name": "paged_state"},
                },
                "ple_rows_1": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "tensor", "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": tokens}, {"kind": "fixed", "value": 16}], "layout": {},
                    },
                    "attrs": {"name": "ple_rows_1"},
                },
                "ple_history_1": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "tensor", "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": ple_hist_rows}, {"kind": "fixed", "value": 64}],
                        "layout": {},
                    },
                    "attrs": {"name": "ple_history_1"},
                },
                "o0": {
                    "op": "core.output",
                    "type": {
                        "kind": "tensor", "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 32}], "layout": {},
                    },
                    "attrs": {"name": "logits"},
                },
            },
        }
        serve_plan = {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {"main": {"parameters": [["input_ids", ["b0"]]], "outputs": [["o0", ["b1"]]]}},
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
                "segment_nbytes": seg_nbytes,
                "nbytes": seg_nbytes,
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

    def _write_manifest(p1, p256):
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
                "nbytes": len(leading) + len(tail_s1) + len(tail_s256),
                "leading_nbytes": len(leading),
                "sha256": files_table["assets/rdata_leading.bin"]["sha256"],
            },
            "files": files_table,
            "programs": [p1, p256],
            "semantic_hash": p1["semantic_hash"],
            "launch_contract_sha256": p1["launch_contract_sha256"],
            "codegen": p1["codegen"],
            "serve_ir": p1["serve_ir"],
            "serve_plan": p1["serve_plan"],
        }
        if "host_staging_tables" not in p1["serve_ir"]["metadata"]:
            _add_host_embedding(manifest, root)
        (root / "artifact.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    # Missing host_staging descriptor when host_staging_tables is declared -> rejected.
    p1_hs = _make_prog(
        "s1", 1, "programs/s1/rdata_tail.bin", "programs/s1/libflagmega_generated.so", tail_s1,
        with_host_staging_meta=True,
    )
    p256_hs = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256,
        with_host_staging_meta=True,
    )
    _write_manifest(p1_hs, p256_hs)
    with pytest.raises(ArtifactError, match="missing its host_staging descriptor"):
        verify_serve_artifact(root, verify_payloads=True)

    # Baseline valid bundle passes.
    p1 = _make_prog("s1", 1, "programs/s1/rdata_tail.bin", "programs/s1/libflagmega_generated.so", tail_s1)
    p256 = _make_prog("s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256)
    _write_manifest(p1, p256)
    verify_serve_artifact(root, verify_payloads=True)

    # 1. Mismatched context_length -> rejected.
    bad_ctx = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256, ctx_len=8192
    )
    _write_manifest(p1, bad_ctx)
    with pytest.raises(ArtifactError, match="context_length"):
        verify_serve_artifact(root, verify_payloads=True)

    # 2. segment_nbytes != leading_nbytes + tail_nbytes -> rejected.
    bad_seg = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256,
        seg_override=len(leading) + len(tail_s256) + 64,
    )
    _write_manifest(p1, bad_seg)
    with pytest.raises(ArtifactError, match="readonly split layout"):
        verify_serve_artifact(root, verify_payloads=True)

    # 3. Mismatched RefType state ABI (different KV page count) -> rejected.
    bad_kv = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256, kv_pages=512
    )
    _write_manifest(p1, bad_kv)
    with pytest.raises(ArtifactError, match="ref_params"):
        verify_serve_artifact(root, verify_payloads=True)

    # 4. Mismatched PLE history shape -> rejected.
    bad_ple = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256,
        ple_hist_rows=16,
    )
    _write_manifest(p1, bad_ple)
    with pytest.raises(ArtifactError, match="ple_history"):
        verify_serve_artifact(root, verify_payloads=True)

    # 5. Export path (write_serve_artifact) also rejects otherwise-valid decode/prefill artifacts
    #    whose context capacity or RefType state ABI disagrees before writing any output.
    from flagmega.artifacts.serve_package import ServeIRModuleProxy, write_serve_artifact

    dec_src = tmp_path / "src_s1"
    pre_src = tmp_path / "src_s256"
    dec_src.mkdir()
    pre_src.mkdir()
    dec_proxy = ServeIRModuleProxy(p1["serve_ir"], p1["serve_plan"])
    bad_kv_proxy = ServeIRModuleProxy(bad_kv["serve_ir"], bad_kv["serve_plan"])
    with pytest.raises(ArtifactError, match="ref_params"):
        write_serve_artifact(
            dec_src,
            tmp_path / "out_bad_export",
            source_manifest={"codegen_backend": "cpp", "target": "amd-gfx1151", "semantic_hash": p1["semantic_hash"]},
            anchor_module=dec_proxy,
            multi_bucket_package=None,
            bucket_runtime_facts={},
            artifact_semantic_hash=p1["semantic_hash"],
            extra_cpp_programs=[(
                "s256",
                pre_src,
                {"codegen_backend": "cpp", "target": "amd-gfx1151", "semantic_hash": bad_kv["semantic_hash"]},
                bad_kv_proxy,
                {},
            )],
        )
    assert not (tmp_path / "out_bad_export").exists()

def test_split_cpp_source_rdata_verifies_tail_digests_and_rejects_source_composed(tmp_path):
    from flagmega.artifacts.rdata import RDATA_INDEX_SCHEMA_V2
    from flagmega.artifacts.serve_package import _verify_source_rdata_for_split
    from flagmega.artifacts.source_layout import SOURCE_LAYOUT_DIGEST, SOURCE_LAYOUT_SCHEMA

    prog = tmp_path / "prog"
    assets = prog / "assets"
    assets.mkdir(parents=True)
    payload = b"\x01" * 1024 + b"\x02" * 256
    img = assets / "rdata.bin"
    img.write_bytes(payload)
    index = {
        "schema": RDATA_INDEX_SCHEMA_V2,
        "image": "rdata.bin",
        "nbytes": len(payload),
        "segment_nbytes": len(payload),
        "chip_count": 1,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "entries": [
            {
                "buffer": "b0",
                "key": "w0",
                "offset": 0,
                "nbytes": 1024,
                "sha256": hashlib.sha256(payload[:1024]).hexdigest(),
            },
            {
                "buffer": "b1",
                "key": "w1",
                "offset": 1024,
                "nbytes": 256,
                "sha256": hashlib.sha256(payload[1024:]).hexdigest(),
            },
        ],
    }
    (assets / "rdata.index.json").write_text(json.dumps(index), encoding="utf-8")

    # Valid source passes verification before split.
    assert _verify_source_rdata_for_split("s256", prog, trust_verified=False)["nbytes"] == len(payload)

    # Same-size corruption in the private tail MUST be caught before splitting.
    corrupted = bytearray(payload)
    corrupted[-1] ^= 0xFF
    img.write_bytes(bytes(corrupted))
    with pytest.raises(ArtifactError):
        _verify_source_rdata_for_split("s256", prog, trust_verified=False)

    # Source-composed rdata layout must be explicitly rejected for split C++ bundles.
    sc_prog = tmp_path / "sc_prog"
    sc_assets = sc_prog / "assets"
    sc_assets.mkdir(parents=True)
    (sc_assets / "rdata.index.json").write_text(
        json.dumps({
            "schema": SOURCE_LAYOUT_SCHEMA,
            "digest_kind": SOURCE_LAYOUT_DIGEST,
            "image": "rdata.bin",
            "nbytes": 0,
            "entries": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="source-composed rdata layout"):
        _verify_source_rdata_for_split("s256", sc_prog, trust_verified=False)

    # Multi-chip source must be explicitly rejected for split C++ bundles.
    mc_prog = tmp_path / "mc_prog"
    mc_assets = mc_prog / "assets"
    mc_assets.mkdir(parents=True)
    (mc_assets / "rdata.bin").write_bytes(payload)
    (mc_assets / "rdata.index.json").write_text(
        json.dumps({**index, "chip_count": 2}), encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="multi-chip rdata"):
        _verify_source_rdata_for_split("s256", mc_prog, trust_verified=False)
