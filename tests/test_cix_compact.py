# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from pathlib import Path
import random

import pytest

from flagmega.serving.arm_ggml import compact
from flagmega.serving.arm_ggml.compact import ArtifactError, pack, restore


def _build_fixture(
    tmp_path: Path,
    *,
    extra_lines: list[str] | None = None,
    seed: int = 42,
) -> tuple[Path, Path, bytes, str, bytes]:
    rng = random.Random(seed)
    root = tmp_path / "image"
    (root / "assets" / "arm").mkdir(parents=True)
    (root / "assets" / "host_tables").mkdir(parents=True)
    (root / "assets" / "model").mkdir(parents=True)

    rdata_size = 4096
    gguf_size = 8192
    rdata = bytearray(rng.randbytes(rdata_size))
    gguf = bytearray(rng.randbytes(gguf_size))

    # Ordinary 2D tensor at offset 0 (like token_embd.weight)
    rdata[0:128] = gguf[3000:3128]

    # MoE triplet blk.0: 4 experts, 3 rows * 16B for gate/up, 4 * 12B for down
    n_experts, n_rows, row_bytes, down_row, down_rows = 4, 3, 16, 12, 4
    gate_exp = n_rows * row_bytes  # 48
    up_exp = gate_exp  # 48
    gu_bytes = gate_exp + up_exp  # 96
    down_exp = down_rows * down_row  # 48
    expert_stride = gu_bytes + down_exp  # 144
    total_span = n_experts * expert_stride  # 576
    gate_base = 256
    up_base = gate_base + row_bytes  # 272
    down_base = gate_base + gu_bytes  # 352
    gate_gguf = 512
    up_gguf = 1024
    down_gguf = 1536

    for e in range(n_experts):
        for r in range(n_rows):
            g_src = gate_gguf + e * gate_exp + r * row_bytes
            u_src = up_gguf + e * up_exp + r * row_bytes
            g_dst = gate_base + e * expert_stride + r * (2 * row_bytes)
            u_dst = up_base + e * expert_stride + r * (2 * row_bytes)
            rdata[g_dst : g_dst + row_bytes] = gguf[g_src : g_src + row_bytes]
            rdata[u_dst : u_dst + row_bytes] = gguf[u_src : u_src + row_bytes]
        d_src = down_gguf + e * down_exp
        d_dst = down_base + e * expert_stride
        rdata[d_dst : d_dst + down_exp] = gguf[d_src : d_src + down_exp]

    # Ordinary 1D and 2D tensors (listed out of rdata order in share.map.in)
    rdata[1000:1064] = gguf[4000:4064]
    rdata[2000:2200] = gguf[5000:5200]

    lines = [
        "FMSHARE 1",
        f"rdata @ROOT@/assets/rdata.bin {rdata_size}",
        f"gguf @GGUF@ {gguf_size}",
        f"tensor blk.0.ffn_down_exps.weight {down_base} {down_row} {expert_stride} {total_span} {down_gguf} {n_experts * down_exp}",
        f"tensor blk.0.ffn_gate_exps.weight {gate_base} {2 * row_bytes} {expert_stride} {total_span} {gate_gguf} {n_experts * gate_exp}",
        f"tensor blk.0.ffn_up_exps.weight {up_base} {2 * row_bytes} {expert_stride} {total_span} {up_gguf} {n_experts * up_exp}",
        "tensor output.weight 2000 20 200 200 5000 200",
        "tensor output_hc_norm.weight 1000 64 64 64 4000 64",
        "tensor token_embd.weight 0 16 128 128 3000 128",
        "private blk.0.private_blob 64 6000",
    ]
    if extra_lines:
        lines.extend(extra_lines)

    (root / "assets" / "arm" / "share.map.in").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    rdata_bytes = bytes(rdata)
    (root / "assets" / "rdata.bin").write_bytes(rdata_bytes)
    gguf_path = root / "assets" / "model" / "model.gguf"
    gguf_path.write_bytes(bytes(gguf))

    expected_delta = (
        rdata_bytes[128:256]
        + rdata_bytes[832:1000]
        + rdata_bytes[1064:2000]
        + rdata_bytes[2200:4096]
    )
    rdata_sha = hashlib.sha256(rdata_bytes).hexdigest()
    return root, gguf_path, rdata_bytes, rdata_sha, expected_delta


def test_pack_and_restore_roundtrip(tmp_path: Path) -> None:
    root, gguf, rdata_bytes, rdata_sha, expected_delta = _build_fixture(tmp_path)
    delta_path = root / "assets" / "host_tables" / "rdata.delta"

    res = pack(root, gguf, delta_path)
    assert res.rdata_size == len(rdata_bytes)
    assert res.rdata_sha256 == rdata_sha
    assert res.delta_size == len(expected_delta)
    assert delta_path.read_bytes() == expected_delta

    rdata_path = root / "assets" / "rdata.bin"
    rdata_path.unlink()

    restored = restore(root, gguf, len(rdata_bytes), rdata_sha)
    assert restored == rdata_path
    assert rdata_path.read_bytes() == rdata_bytes
    assert list((root / "assets").glob(".rdata.bin.tmp.*")) == []


def test_bounded_memory_sub_expert_chunking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, gguf, rdata_bytes, rdata_sha, expected_delta = _build_fixture(tmp_path)
    delta_path = root / "assets" / "host_tables" / "rdata.delta"
    monkeypatch.setattr(compact, "CHUNK_BYTES", 40)

    pack(root, gguf, delta_path)
    assert delta_path.read_bytes() == expected_delta

    (root / "assets" / "rdata.bin").unlink()
    restore(root, gguf, len(rdata_bytes), rdata_sha)
    assert (root / "assets" / "rdata.bin").read_bytes() == rdata_bytes


def test_duplicate_identical_mappings_deduplicated(tmp_path: Path) -> None:
    extra = [
        "tensor tied_output.weight 0 16 128 128 3000 128",
        "tensor blk.0.ffn_gate_exps.weight 256 32 144 576 512 192",
    ]
    root, gguf, rdata_bytes, rdata_sha, expected_delta = _build_fixture(
        tmp_path, extra_lines=extra
    )
    delta_path = root / "assets" / "host_tables" / "rdata.delta"

    pack(root, gguf, delta_path)
    assert delta_path.read_bytes() == expected_delta
    (root / "assets" / "rdata.bin").unlink()
    restore(root, gguf, len(rdata_bytes), rdata_sha)
    assert (root / "assets" / "rdata.bin").read_bytes() == rdata_bytes


def test_duplicate_same_interval_different_gguf_offset(tmp_path: Path) -> None:
    root, gguf, rdata_bytes, rdata_sha, _ = _build_fixture(tmp_path)
    # Copy token_embd bytes to a second gguf offset (6000) so both match
    gguf_data = bytearray(gguf.read_bytes())
    gguf_data[6000:6128] = gguf_data[3000:3128]
    gguf.write_bytes(bytes(gguf_data))
    map_path = root / "assets" / "arm" / "share.map.in"
    map_path.write_text(
        map_path.read_text(encoding="utf-8")
        + "tensor alias_embd.weight 0 16 128 128 6000 128\n",
        encoding="utf-8",
    )

    delta_path = root / "assets" / "host_tables" / "rdata.delta"
    pack(root, gguf, delta_path)
    (root / "assets" / "rdata.bin").unlink()
    restore(root, gguf, len(rdata_bytes), rdata_sha)
    assert (root / "assets" / "rdata.bin").read_bytes() == rdata_bytes

    # Flip one byte in the duplicate gguf source -> conflict must be rejected
    gguf_data[6005] ^= 0xFF
    gguf.write_bytes(bytes(gguf_data))
    (root / "assets" / "rdata.bin").unlink()
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)


def test_restore_does_not_overwrite_existing_rdata(tmp_path: Path) -> None:
    root, gguf, rdata_bytes, rdata_sha, _ = _build_fixture(tmp_path)
    delta_path = root / "assets" / "host_tables" / "rdata.delta"
    pack(root, gguf, delta_path)

    rdata_path = root / "assets" / "rdata.bin"
    sentinel = b"pre-existing-rdata-do-not-overwrite"
    rdata_path.write_bytes(sentinel)

    out = restore(root, gguf, len(rdata_bytes), rdata_sha)
    assert out == rdata_path
    assert rdata_path.read_bytes() == sentinel


def test_pack_detects_covered_byte_mismatch(tmp_path: Path) -> None:
    root, gguf, rdata_bytes, _, _ = _build_fixture(tmp_path)
    bad = bytearray(rdata_bytes)
    bad[260] ^= 0x01  # inside blk.0 expert triplet
    (root / "assets" / "rdata.bin").write_bytes(bytes(bad))
    delta_path = root / "assets" / "host_tables" / "rdata.delta"

    with pytest.raises(ArtifactError):
        pack(root, gguf, delta_path)
    assert not delta_path.exists()


def test_restore_rejects_bad_hash_and_cleans_temp(tmp_path: Path) -> None:
    root, gguf, rdata_bytes, _, _ = _build_fixture(tmp_path)
    delta_path = root / "assets" / "host_tables" / "rdata.delta"
    pack(root, gguf, delta_path)
    (root / "assets" / "rdata.bin").unlink()

    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), "0" * 64)
    assert not (root / "assets" / "rdata.bin").exists()
    assert list((root / "assets").glob(".rdata.bin.tmp.*")) == []


def test_rejects_truncation_and_bounds_and_partial_overlap(tmp_path: Path) -> None:
    root, gguf, rdata_bytes, rdata_sha, _ = _build_fixture(tmp_path)
    delta_path = root / "assets" / "host_tables" / "rdata.delta"
    pack(root, gguf, delta_path)
    (root / "assets" / "rdata.bin").unlink()

    # Truncated delta
    orig_delta = delta_path.read_bytes()
    delta_path.write_bytes(orig_delta[:-1])
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)
    delta_path.write_bytes(orig_delta)

    # Truncated gguf
    orig_gguf = gguf.read_bytes()
    gguf.write_bytes(orig_gguf[:-1])
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)
    gguf.write_bytes(orig_gguf)

    # Partial overlap in share.map.in
    map_path = root / "assets" / "arm" / "share.map.in"
    orig_map = map_path.read_text(encoding="utf-8")
    map_path.write_text(
        orig_map + "tensor overlap.weight 100 16 64 64 3000 64\n",
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)

    # Out of bounds rdata
    map_path.write_text(
        orig_map + "tensor oob.weight 4000 16 128 128 3000 128\n",
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)

    # Incomplete expert triplet
    map_path.write_text(
        orig_map + "tensor blk.1.ffn_gate_exps.weight 1200 32 144 576 512 192\n",
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)


def test_path_safety_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    root, gguf, rdata_bytes, rdata_sha, _ = _build_fixture(tmp_path)
    delta_path = root / "assets" / "host_tables" / "rdata.delta"
    pack(root, gguf, delta_path)
    rdata_path = root / "assets" / "rdata.bin"
    rdata_path.unlink()

    # Symlink at rdata.bin pointing outside root
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"secret")
    rdata_path.symlink_to(outside)
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)
    assert outside.read_bytes() == b"secret"
    rdata_path.unlink()

    # Path traversal in share.map.in
    map_path = root / "assets" / "arm" / "share.map.in"
    orig_map = map_path.read_text(encoding="utf-8")
    map_path.write_text(
        orig_map.replace("@ROOT@/assets/rdata.bin", "@ROOT@/../escape.bin"),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)

    # Unsafe gguf path in share.map.in
    map_path.write_text(
        orig_map.replace("@GGUF@", "/etc/passwd"),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)
    map_path.write_text(orig_map, encoding="utf-8")

    # Symlink escaping root for rdata.delta
    outside_delta = tmp_path / "outside.delta"
    outside_delta.write_bytes(delta_path.read_bytes())
    delta_path.unlink()
    delta_path.symlink_to(outside_delta)
    with pytest.raises(ArtifactError):
        restore(root, gguf, len(rdata_bytes), rdata_sha)


def test_full_coverage_zero_delta_and_zero_tensors(tmp_path: Path) -> None:
    # 100% covered (0-byte delta)
    root1 = tmp_path / "full"
    (root1 / "assets" / "arm").mkdir(parents=True)
    (root1 / "assets" / "host_tables").mkdir(parents=True)
    payload = b"abcdefgh" * 8
    (root1 / "assets" / "rdata.bin").write_bytes(payload)
    gguf1 = tmp_path / "full.gguf"
    gguf1.write_bytes(payload)
    (root1 / "assets" / "arm" / "share.map.in").write_text(
        "FMSHARE 1\n"
        f"rdata @ROOT@/assets/rdata.bin {len(payload)}\n"
        f"gguf @GGUF@ {len(payload)}\n"
        f"tensor all.weight 0 8 {len(payload)} {len(payload)} 0 {len(payload)}\n",
        encoding="utf-8",
    )
    delta1 = root1 / "assets" / "host_tables" / "rdata.delta"
    res1 = pack(root1, gguf1, delta1)
    assert res1.delta_size == 0
    assert delta1.read_bytes() == b""
    (root1 / "assets" / "rdata.bin").unlink()
    restore(root1, gguf1, len(payload), res1.rdata_sha256)
    assert (root1 / "assets" / "rdata.bin").read_bytes() == payload

    # 0 tensors (100% delta)
    root2 = tmp_path / "empty_map"
    (root2 / "assets" / "arm").mkdir(parents=True)
    (root2 / "assets" / "host_tables").mkdir(parents=True)
    (root2 / "assets" / "rdata.bin").write_bytes(payload)
    (root2 / "assets" / "arm" / "share.map.in").write_text(
        "FMSHARE 1\n"
        f"rdata @ROOT@/assets/rdata.bin {len(payload)}\n"
        f"gguf @GGUF@ {len(payload)}\n",
        encoding="utf-8",
    )
    delta2 = root2 / "assets" / "host_tables" / "rdata.delta"
    res2 = pack(root2, gguf1, delta2)
    assert res2.delta_size == len(payload)
    (root2 / "assets" / "rdata.bin").unlink()
    restore(root2, gguf1, len(payload), res2.rdata_sha256)
    assert (root2 / "assets" / "rdata.bin").read_bytes() == payload
