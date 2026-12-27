# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

import flagmega.serving.arm_ggml as arm_ggml
from flagmega.abi.native.ggml import MANIFEST_HEADER, SHARE_MAP_HEADER
from flagmega.errors import ArtifactError

_UNSET = object()


def _spec(data: bytes) -> dict[str, object]:
    return {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _write(path: Path, data: bytes) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _spec(data)


def _patch_compact_restore(monkeypatch: pytest.MonkeyPatch, fn) -> None:
    fake_mod = types.ModuleType("flagmega.serving.arm_ggml.compact")
    fake_mod.restore = fn
    monkeypatch.setitem(sys.modules, "flagmega.serving.arm_ggml.compact", fake_mod)
    monkeypatch.setattr(arm_ggml, "compact", fake_mod, raising=False)


def _patch_serve_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    def _read(root: Path) -> dict:
        return json.loads((root / "artifact.json").read_text(encoding="utf-8"))

    def _verify(root: Path, *, verify_payloads: bool = True):
        assert verify_payloads is False
        return _read(root), object(), None

    monkeypatch.setattr(arm_ggml, "read_artifact_manifest", _read)
    monkeypatch.setattr(arm_ggml, "verify_serve_artifact", _verify)


def _build_bundle(
    tmp_path: Path,
    *,
    compact: bool = True,
    include_rdata: bool = False,
    compact_override: object = _UNSET,
) -> dict[str, object]:
    root = tmp_path / "bundle"
    root.mkdir(parents=True, exist_ok=True)
    rdata_bytes = b"reconstructed-rdata-payload-v1"
    gguf_bytes = b"GGUF-bundled-model-payload"
    delta_bytes = b"delta-host-table-payload"

    files: dict[str, dict[str, object]] = {}
    for idx, _, rel in arm_ggml._PROGRAMS:
        files[rel] = _write(root / rel, f"so-program-{idx}".encode("utf-8"))

    if include_rdata:
        files["assets/rdata.bin"] = _write(root / "assets/rdata.bin", rdata_bytes)
    else:
        files["assets/rdata.bin"] = _spec(rdata_bytes)

    descriptor = {
        "schema": arm_ggml.SERVE_ARTIFACT_SCHEMA,
        "target": "cpu-aarch64",
        "codegen_backend": "cpp",
        "files": {
            "libflagmega_generated.so": files["libflagmega_generated.so"],
        },
    }
    files["artifact.json"] = _write(
        root / "artifact.json",
        json.dumps(descriptor, sort_keys=True).encode("utf-8"),
    )

    share_map_in = "\n".join(
        [
            SHARE_MAP_HEADER,
            f"rdata @ROOT@/assets/rdata.bin {len(rdata_bytes)}",
            f"gguf @GGUF@ {len(gguf_bytes)}",
            "",
        ]
    ).encode("utf-8")
    files["assets/arm/share.map.in"] = _write(root / "assets/arm/share.map.in", share_map_in)

    manifest_in = "\n".join(
        [
            MANIFEST_HEADER,
            "policy cpu-worker/v1 8",
            "kv_layout llama",
            "capacity 2048",
            f"rdata {len(rdata_bytes)} {files['assets/rdata.bin']['sha256']}",
            "share_map @STATE@/share.map",
            *(
                f"program {idx} {rows} 1 @ROOT@/{rel} {files[rel]['sha256']}"
                for idx, rows, rel in arm_ggml._PROGRAMS
            ),
            "",
        ]
    ).encode("utf-8")
    files["assets/arm/ggml-cpu.manifest.in"] = _write(
        root / "assets/arm/ggml-cpu.manifest.in", manifest_in
    )

    if compact:
        gguf_path = root / "assets/model/model.gguf"
        gguf_spec = _write(gguf_path, gguf_bytes)
    else:
        gguf_path = tmp_path / "external.gguf"
        gguf_spec = _write(gguf_path, gguf_bytes)

    manifest: dict[str, object] = {
        "schema": "flagmega.arm-ggml/v1",
        "hardware": arm_ggml.ARM_GGML_HARDWARE,
        "target": "cpu-aarch64",
        "context": 2048,
        "workers": 8,
        "rows": [1, 512, 128, 32, 8],
        "quantization": "q4_0",
        "files": files,
        "gguf": gguf_spec,
    }
    if compact_override is not _UNSET:
        manifest["compact"] = compact_override
    elif compact:
        delta_spec = _write(root / "assets/host_tables/rdata.delta", delta_bytes)
        manifest["compact"] = {"assets/host_tables/rdata.delta": delta_spec}

    raw = json.dumps(manifest, sort_keys=True).encode("utf-8")
    (root / "arm-ggml.json").write_bytes(raw)
    pin = hashlib.sha256(raw).hexdigest()
    return {
        "root": root,
        "gguf": gguf_path,
        "pin": pin,
        "manifest": manifest,
        "rdata_bytes": rdata_bytes,
        "gguf_bytes": gguf_bytes,
        "delta_bytes": delta_bytes,
    }


def test_official_compact_pin_placeholder_constant() -> None:
    digest = arm_ggml.OFFICIAL_COMPACT_MANIFEST_SHA256
    assert isinstance(digest, str)
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)


def test_verify_arm_ggml_compact_restores_missing_rdata_and_reuses_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    gguf: Path = bundle["gguf"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    rdata_bytes: bytes = bundle["rdata_bytes"]  # type: ignore[assignment]
    calls: list[tuple[Path, Path, int, str]] = []

    def _restore(r: Path, g: Path, size: int, sha: str) -> None:
        calls.append((r, g, size, sha))
        (r / "assets/rdata.bin").write_bytes(rdata_bytes)

    _patch_compact_restore(monkeypatch, _restore)

    manifest = arm_ggml.verify_arm_ggml(root, None, pin)
    assert manifest["schema"] == "flagmega.arm-ggml/v1"
    assert len(calls) == 1
    assert calls[0] == (
        root.resolve(),
        gguf.resolve(),
        len(rdata_bytes),
        hashlib.sha256(rdata_bytes).hexdigest(),
    )
    assert (root / "assets/rdata.bin").read_bytes() == rdata_bytes

    # Second call sees verified assets/rdata.bin and does not invoke restore again.
    arm_ggml.verify_arm_ggml(root, gguf, pin)
    assert len(calls) == 1


def test_verify_configured_compact_with_official_pin_without_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    gguf: Path = bundle["gguf"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    rdata_bytes: bytes = bundle["rdata_bytes"]  # type: ignore[assignment]
    called = 0

    def _restore(r: Path, g: Path, size: int, sha: str) -> None:
        nonlocal called
        called += 1
        (r / "assets/rdata.bin").write_bytes(rdata_bytes)

    _patch_compact_restore(monkeypatch, _restore)
    _patch_serve_artifact(monkeypatch)
    monkeypatch.delenv("FLAGMEGA_ARM_GGUF", raising=False)
    monkeypatch.delenv("FLAGMEGA_ARM_MANIFEST_SHA256", raising=False)
    monkeypatch.setattr(arm_ggml, "OFFICIAL_COMPACT_MANIFEST_SHA256", pin)

    verified = arm_ggml.verify_configured_arm_ggml(root)
    assert called == 1
    assert verified.gguf == gguf.resolve()
    assert verified.pin == pin


def test_verify_configured_compact_ignores_env_gguf_and_supports_env_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    gguf: Path = bundle["gguf"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    rdata_bytes: bytes = bundle["rdata_bytes"]  # type: ignore[assignment]

    def _restore(r: Path, g: Path, size: int, sha: str) -> None:
        (r / "assets/rdata.bin").write_bytes(rdata_bytes)

    _patch_compact_restore(monkeypatch, _restore)
    _patch_serve_artifact(monkeypatch)
    monkeypatch.setenv("FLAGMEGA_ARM_GGUF", "relative/nonexistent.gguf")
    monkeypatch.setenv("FLAGMEGA_ARM_MANIFEST_SHA256", pin)

    verified = arm_ggml.verify_configured_arm_ggml(root)
    assert verified.gguf == gguf.resolve()
    assert verified.pin == pin


def test_legacy_bundle_v1_compatibility_and_pin_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_bundle(tmp_path, compact=False, include_rdata=True)
    root: Path = bundle["root"]  # type: ignore[assignment]
    gguf: Path = bundle["gguf"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    called = 0

    def _restore(*args) -> None:
        nonlocal called
        called += 1

    _patch_compact_restore(monkeypatch, _restore)
    _patch_serve_artifact(monkeypatch)
    monkeypatch.setenv("FLAGMEGA_ARM_GGUF", str(gguf))
    monkeypatch.delenv("FLAGMEGA_ARM_MANIFEST_SHA256", raising=False)

    with pytest.raises(ArtifactError):
        arm_ggml.verify_configured_arm_ggml(root)

    # Even if hardcoded official pin matched a legacy manifest, legacy without env pin must fail.
    monkeypatch.setattr(arm_ggml, "OFFICIAL_COMPACT_MANIFEST_SHA256", pin)
    with pytest.raises(ArtifactError):
        arm_ggml.verify_configured_arm_ggml(root)

    monkeypatch.setenv("FLAGMEGA_ARM_MANIFEST_SHA256", pin)
    verified = arm_ggml.verify_configured_arm_ggml(root)
    assert verified.gguf == gguf.resolve()
    assert verified.pin == pin
    assert called == 0


def test_compact_bundle_unpinned_non_official_fails_without_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    called = 0

    def _restore(*args) -> None:
        nonlocal called
        called += 1

    _patch_compact_restore(monkeypatch, _restore)
    _patch_serve_artifact(monkeypatch)
    monkeypatch.delenv("FLAGMEGA_ARM_GGUF", raising=False)
    monkeypatch.delenv("FLAGMEGA_ARM_MANIFEST_SHA256", raising=False)

    with pytest.raises(ArtifactError):
        arm_ggml.verify_configured_arm_ggml(root)
    assert called == 0


@pytest.mark.parametrize(
    "tamper_target",
    [
        "pin",
        "assets/model/model.gguf",
        "assets/host_tables/rdata.delta",
        "assets/arm/share.map.in",
        "libflagmega_generated.so",
    ],
)
def test_compact_verifies_all_inputs_before_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper_target: str
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    called = 0

    def _restore(*args) -> None:
        nonlocal called
        called += 1

    _patch_compact_restore(monkeypatch, _restore)

    if tamper_target == "pin":
        pin = "f" * 64 if pin != "f" * 64 else "0" * 64
    else:
        (root / tamper_target).write_bytes(b"tampered")

    with pytest.raises(ArtifactError):
        arm_ggml.verify_arm_ggml(root, None, pin)
    assert called == 0


def test_compact_corrupted_existing_rdata_fails_without_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=True)
    root: Path = bundle["root"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    (root / "assets/rdata.bin").write_bytes(b"corrupted")
    called = 0

    def _restore(*args) -> None:
        nonlocal called
        called += 1

    _patch_compact_restore(monkeypatch, _restore)
    with pytest.raises(ArtifactError):
        arm_ggml.verify_arm_ggml(root, None, pin)
    assert called == 0


@pytest.mark.parametrize("mode", ["wrong_bytes", "missing", "symlink"])
def test_compact_post_restore_verification_rejects_bad_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    rdata_bytes: bytes = bundle["rdata_bytes"]  # type: ignore[assignment]
    outside = tmp_path / "outside-rdata.bin"
    outside.write_bytes(rdata_bytes)

    def _restore(r: Path, g: Path, size: int, sha: str) -> None:
        target = r / "assets/rdata.bin"
        if mode == "wrong_bytes":
            target.write_bytes(b"wrong-output")
        elif mode == "symlink":
            target.symlink_to(outside)

    _patch_compact_restore(monkeypatch, _restore)
    with pytest.raises(ArtifactError):
        arm_ggml.verify_arm_ggml(root, None, pin)


@pytest.mark.parametrize(
    "bad_compact",
    [
        None,
        {},
        [],
        {"assets/host_tables/other.delta": {"nbytes": 1, "sha256": "a" * 64}},
        {
            "assets/host_tables/rdata.delta": {"nbytes": 1, "sha256": "a" * 64},
            "extra": {"nbytes": 1, "sha256": "a" * 64},
        },
        {"assets/host_tables/rdata.delta": {"nbytes": -1, "sha256": "a" * 64}},
        {"assets/host_tables/rdata.delta": {"nbytes": True, "sha256": "a" * 64}},
        {"assets/host_tables/rdata.delta": {"nbytes": 1, "sha256": "A" * 64}},
        {"assets/host_tables/rdata.delta": {"nbytes": 1, "sha256": "a" * 64, "extra": 1}},
    ],
)
def test_invalid_compact_does_not_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_compact: object
) -> None:
    bundle = _build_bundle(
        tmp_path, compact=True, include_rdata=True, compact_override=bad_compact
    )
    root: Path = bundle["root"]  # type: ignore[assignment]
    gguf: Path = bundle["gguf"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    called = 0

    def _restore(*args) -> None:
        nonlocal called
        called += 1

    _patch_compact_restore(monkeypatch, _restore)
    _patch_serve_artifact(monkeypatch)
    monkeypatch.setenv("FLAGMEGA_ARM_GGUF", str(gguf))
    monkeypatch.setenv("FLAGMEGA_ARM_MANIFEST_SHA256", pin)

    with pytest.raises(ArtifactError):
        arm_ggml.verify_arm_ggml(root, gguf, pin)
    with pytest.raises(ArtifactError):
        arm_ggml.verify_configured_arm_ggml(root)
    assert called == 0


@pytest.mark.parametrize(
    "rel",
    [
        "assets/model/model.gguf",
        "assets/host_tables/rdata.delta",
        "assets/arm/share.map.in",
    ],
)
def test_compact_rejects_input_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    target = root / rel
    outside = tmp_path / "outside.bin"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    called = 0

    def _restore(*args) -> None:
        nonlocal called
        called += 1

    _patch_compact_restore(monkeypatch, _restore)
    with pytest.raises(ArtifactError):
        arm_ggml.verify_arm_ggml(root, None, pin)
    assert called == 0


@pytest.mark.parametrize("kind", ["dangling_outside", "existing_outside", "in_root"])
def test_compact_rejects_rdata_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=False)
    root: Path = bundle["root"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    rdata_bytes: bytes = bundle["rdata_bytes"]  # type: ignore[assignment]
    rdata_link = root / "assets/rdata.bin"

    if kind == "dangling_outside":
        rdata_link.symlink_to(tmp_path / "missing-outside.bin")
    elif kind == "existing_outside":
        outside = tmp_path / "outside-rdata.bin"
        outside.write_bytes(rdata_bytes)
        rdata_link.symlink_to(outside)
    else:
        rdata_link.symlink_to(root / "assets/model/model.gguf")

    called = 0

    def _restore(*args) -> None:
        nonlocal called
        called += 1

    _patch_compact_restore(monkeypatch, _restore)
    with pytest.raises(ArtifactError):
        arm_ggml.verify_arm_ggml(root, None, pin)
    assert called == 0


def test_compact_rejects_external_gguf_and_renders_bundled_gguf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_bundle(tmp_path, compact=True, include_rdata=True)
    root: Path = bundle["root"]  # type: ignore[assignment]
    gguf: Path = bundle["gguf"]  # type: ignore[assignment]
    pin: str = bundle["pin"]  # type: ignore[assignment]
    manifest: dict = bundle["manifest"]  # type: ignore[assignment]
    external = tmp_path / "other.gguf"
    external.write_bytes(bundle["gguf_bytes"])  # type: ignore[arg-type]

    with pytest.raises(ArtifactError):
        arm_ggml.verify_arm_ggml(root, external, pin)
    with pytest.raises(ArtifactError):
        arm_ggml.render_arm_ggml(root, external, tmp_path / "state-bad", manifest)

    state = tmp_path / "state-ok"
    arm_ggml.render_arm_ggml(root, gguf, state, manifest)
    assert f"gguf {gguf.resolve()} " in (state / "share.map").read_text(encoding="utf-8")
