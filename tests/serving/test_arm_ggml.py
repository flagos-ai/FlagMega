# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
import pytest
from flagmega.errors import ArtifactError
from flagmega.serving.arm_ggml import render_arm_ggml, verify_arm_ggml

ROWS = [1, 512, 128, 32, 8]
PROGS = ["libflagmega_generated.so", *(f"buckets/prefill{r}/libflagmega_generated.so" for r in ROWS[1:])]


def _write(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def bundle(tmp_path: Path):
    base = tmp_path.resolve()
    root, gguf, state = base / "bundle", base / "model.gguf", base / "state"
    state.mkdir(mode=0o700)
    gguf_meta = _write(gguf, b"GGUF\x03\x00\x00\x00tiny-q4_0")
    files = {
        "artifact.json": _write(root / "artifact.json", b'{"ok":true}\n'),
        "assets/rdata.bin": _write(root / "assets/rdata.bin", b"\x01\x02\x03\x04rdata"),
    }
    for rel in PROGS:
        files[rel] = _write(root / rel, f"ELF-{rel}".encode())
    share_in = f"FMSHARE 1\nrdata @ROOT@/assets/rdata.bin {files['assets/rdata.bin']['nbytes']}\ngguf @GGUF@ {gguf_meta['nbytes']}\n"
    manifest_in = (
        "\n".join(
            [
                "share_map @STATE@/share.map",
                *(
                    f"program {i} {r} 1 @ROOT@/{p} {files[p]['sha256']}"
                    for i, (r, p) in enumerate(zip(ROWS, PROGS, strict=True))
                ),
            ]
        )
        + "\n"
    )
    files["assets/arm/share.map.in"] = _write(root / "assets/arm/share.map.in", share_in.encode())
    files["assets/arm/ggml-cpu.manifest.in"] = _write(root / "assets/arm/ggml-cpu.manifest.in", manifest_in.encode())
    doc = {
        "schema": "flagmega.arm-ggml/v1",
        "hardware": "armv9-cix-p1",
        "target": "cpu-aarch64",
        "context": 2048,
        "workers": 8,
        "rows": ROWS,
        "quantization": "q4_0",
        "files": files,
        "gguf": gguf_meta,
    }
    pin = _write(root / "arm-ggml.json", json.dumps(doc, sort_keys=True).encode())["sha256"]
    return root, gguf, state, pin


def test_verify_and_render_ok(bundle):
    root, gguf, state, pin = bundle
    manifest = verify_arm_ggml(root, gguf, pin)
    assert manifest["schema"] == "flagmega.arm-ggml/v1" and manifest["rows"] == ROWS and len(manifest["files"]) == 9
    render_arm_ggml(root, gguf, state, manifest)
    share = (state / "share.map").read_text().splitlines()
    assert share[:3] == [
        "FMSHARE 1",
        f"rdata {root}/assets/rdata.bin {manifest['files']['assets/rdata.bin']['nbytes']}",
        f"gguf {gguf} {manifest['gguf']['nbytes']}",
    ]
    lines = (state / "ggml-cpu.manifest").read_text().splitlines()
    assert lines[0] == f"share_map {state}/share.map"
    assert lines[1:] == [
        f"program {i} {r} 1 {root}/{p} {manifest['files'][p]['sha256']}"
        for i, (r, p) in enumerate(zip(ROWS, PROGS, strict=True))
    ]
    assert all(tok not in "\n".join(share + lines) for tok in ("@ROOT@", "@GGUF@", "@STATE@"))


def test_truncated_file(bundle):
    root, gguf, _, pin = bundle
    (root / "assets/rdata.bin").write_bytes(b"\x01")
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, pin)


def test_swapped_gguf(bundle):
    root, gguf, _, pin = bundle
    other = gguf.with_name("other.gguf")
    other.write_bytes(b"GGUF\x03\x00\x00\x00other-q4")
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, other, pin)


def test_wrong_pin(bundle):
    root, gguf, _, pin = bundle
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, ("0" if pin[0] != "0" else "1") + pin[1:])


def test_path_escape(bundle):
    root, gguf, _, pin = bundle
    outside, target = root.parent / "escape.bin", root / "assets/rdata.bin"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, pin)
    doc = json.loads((root / "arm-ggml.json").read_text())
    doc["files"]["../escape.bin"] = doc["files"].pop("assets/rdata.bin")
    pin2 = _write(root / "arm-ggml.json", json.dumps(doc).encode())["sha256"]
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, pin2)
