# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for serve artifact asset and backend registry composition."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flagmega.artifacts.core.registry import ServeAssetPlugin, ServeAssetRegistry
from flagmega.artifacts.serve.pack import _copy_shared_auxiliary_assets, _resolve_asset_registry
from flagmega.errors import ArtifactError


def test_custom_serve_asset_registry_composes_over_builtin_plugins(tmp_path: Path):
    src_root = tmp_path / "src_artifact"
    dst_root = tmp_path / "dst_serve"
    src_root.mkdir()
    dst_root.mkdir()

    eb_dir = src_root / "assets" / "expert-bank" / "abc"
    eb_dir.mkdir(parents=True)
    (eb_dir / "manifest.json").write_text(json.dumps({"experts": 2}), encoding="utf-8")
    (eb_dir / "bank.bin").write_bytes(b"bank-bytes")

    hs_dir = src_root / "assets" / "host-staging"
    hs_dir.mkdir(parents=True)
    (hs_dir / "0000.bin").write_bytes(b"host-bytes")

    manifest = {
        "expert_bank": {
            "packing_manifest": "assets/expert-bank/abc/manifest.json",
            "roots": {"layer_desc": {"path": "assets/expert-bank/abc/bank.bin"}},
        },
        "host_staging": {
            "sources": [{"path": "assets/host-staging/0000.bin"}],
        },
    }

    custom = ServeAssetRegistry()
    custom.register(ServeAssetPlugin(name="custom_sidecar", required_files=lambda _manifest: ()))
    resolved = _resolve_asset_registry(custom)
    assert resolved.get("custom_sidecar") is not None
    assert resolved.get("expert_bank") is not None
    assert resolved.get("host_staging") is not None

    copied = _copy_shared_auxiliary_assets(src_root, dst_root, manifest, resolved)
    assert "assets/expert-bank/abc/manifest.json" in copied
    assert "assets/expert-bank/abc/bank.bin" in copied
    assert "assets/host-staging/0000.bin" in copied
    assert (dst_root / "assets" / "expert-bank" / "abc" / "bank.bin").read_bytes() == b"bank-bytes"
    assert (dst_root / "assets" / "host-staging" / "0000.bin").read_bytes() == b"host-bytes"


def test_copy_shared_auxiliary_assets_rejects_missing_required_plugin(tmp_path: Path):
    empty = ServeAssetRegistry()
    manifest = {"expert_bank": {"descriptor": "assets/expert_bank/descriptor.json"}}
    with pytest.raises(ArtifactError, match="expert_bank"):
        _copy_shared_auxiliary_assets(tmp_path, tmp_path / "dst", manifest, empty)


def test_cpp_multi_program_bundle_forwards_custom_asset_manifest_and_verifier_registries(
    tmp_path: Path, monkeypatch,
):
    from flagmega.artifacts.core.registry import DEFAULT_SERVE_BACKENDS
    from flagmega.artifacts.serve.backends.cpp import pack as cpp_pack

    # Verify the C++ multi-program writer accepts resolved registries, propagates custom
    # manifest_key entries, and forwards both registries to verify_serve_artifact.
    seen_verify: dict[str, object] = {}

    def fake_verify(path, *, verify_payloads=True, trust_verified=False, backends=None, assets=None):
        seen_verify["manifest"] = json.loads((Path(path) / "artifact.json").read_text(encoding="utf-8"))
        seen_verify["backends"] = backends
        seen_verify["assets"] = assets

    monkeypatch.setattr(cpp_pack, "verify_serve_artifact", fake_verify)
    monkeypatch.setattr(cpp_pack, "_program_token_count", lambda _m: 1)
    monkeypatch.setattr(cpp_pack, "_validate_cpp_bundle_compatibility", lambda *a, **k: None)
    monkeypatch.setattr(cpp_pack, "_require_cpp_bundle_staging", lambda *a, **k: None)
    monkeypatch.setattr(
        cpp_pack, "_verify_source_rdata_for_split",
        lambda *a, **k: {"image": "rdata.bin", "segment_nbytes": 16, "nbytes": 16},
    )
    monkeypatch.setattr(cpp_pack, "_common_leading_rdata_bytes", lambda *a, **k: 16)
    monkeypatch.setattr(cpp_pack, "_copy_slice_and_hash", lambda *a, **k: "0" * 64)
    monkeypatch.setattr(cpp_pack, "_extract_serve_ir_and_plan", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(cpp_pack, "_strip_codegen_for_serve", lambda codegen, *_a, **_k: dict(codegen))

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "assets").mkdir(parents=True)
    (src / "assets" / "rdata.bin").write_bytes(b"0" * 16)
    (src / "libdemo.so").write_bytes(b"elf")
    dst.mkdir()

    custom = ServeAssetRegistry()
    custom.register(
        ServeAssetPlugin(
            name="custom_sidecar",
            required_files=lambda manifest: (manifest["custom_sidecar"]["path"],),
            manifest_key="custom_sidecar",
        )
    )
    resolved_assets = _resolve_asset_registry(custom)
    source_manifest = {
        "target": "cpu-aarch64",
        "codegen_backend": "cpp",
        "semantic_hash": "abc",
        "codegen": {"library": "libdemo.so"},
        "rdata": {"image": "assets/rdata.bin", "nbytes": 0},
        "custom_sidecar": {"path": "assets/sidecar.bin"},
    }
    cpp_pack._write_cpp_bundle_serve_artifact(
        src,
        dst,
        source_manifest=source_manifest,
        decode_module=object(),
        decode_facts={},
        extra_cpp_programs=(),
        files={},
        artifact_semantic_hash="hash-1",
        verify=True,
        backends=DEFAULT_SERVE_BACKENDS,
        assets=resolved_assets,
    )
    assert seen_verify["backends"] is DEFAULT_SERVE_BACKENDS
    assert seen_verify["assets"] is resolved_assets
    assert seen_verify["manifest"]["custom_sidecar"] == {"path": "assets/sidecar.bin"}

    # Presence of a registered key with a null descriptor must also be preserved for verification.
    seen_verify.clear()
    null_manifest = {**source_manifest, "custom_sidecar": None}
    cpp_pack._write_cpp_bundle_serve_artifact(
        src,
        dst,
        source_manifest=null_manifest,
        decode_module=object(),
        decode_facts={},
        extra_cpp_programs=(),
        files={},
        artifact_semantic_hash="hash-2",
        verify=True,
        backends=DEFAULT_SERVE_BACKENDS,
        assets=resolved_assets,
    )
    assert "custom_sidecar" in seen_verify["manifest"]
    assert seen_verify["manifest"]["custom_sidecar"] is None
