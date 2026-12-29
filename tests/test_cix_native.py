# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from pathlib import Path

import pytest


def test_verify_cix_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from flagmega.serving.cix import image as vmod

    def swap(s: Path, d: Path) -> None:
        s.rename(d)
        s.symlink_to(d)

    pin = _make_stub_image(ok := tmp_path / "ok", monkeypatch)
    assert vmod.has_cix_image(ok) and vmod.verify_cix_image(ok) == pin
    for name, match, mut in (
        ("tamper_file", "integrity", lambda r: (r / "assets/rdata.bin").write_bytes(b"X" * 22) and r),
        ("tamper_manifest", "Untrusted", lambda r: (r / vmod._MANIFEST_NAME).write_text("{}", "utf-8") and r),
        ("missing", "Missing", lambda r: (r / "buckets/prefill8/libflagmega_generated.so").unlink() or r),
        ("symlink_file", "Symlink", lambda r: swap(r / "artifact.json", tmp_path / "ext_a") or r),
        ("symlink_dir", "Symlink", lambda r: swap(r / "assets", tmp_path / "ext_d") or r),
        ("symlink_root", "real directory", lambda r: (tmp_path / "rlink").symlink_to(r) or tmp_path / "rlink"),
    ):
        _make_stub_image(root := tmp_path / name, monkeypatch)
        with pytest.raises(vmod.ArtifactError, match=match):
            vmod.verify_cix_image(mut(root))


@pytest.fixture
def cix_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    np, _ = pytest.importorskip("numpy"), pytest.importorskip("torch")
    from flagmega.serving.cix import backend as cmod

    root = tmp_path / "cix_rt"
    (root / "assets/host_tables").mkdir(parents=True)
    ple = {
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "eos_token_id": 9,
        "layer_multipliers": [1, 3, 5],
        "head_offsets": [h * 8 for h in range(16)],
        "head_vocab_sizes": [8] * 16,
    }
    (root / "assets/host_tables/ple.json").write_text(json.dumps(ple), encoding="utf-8")
    (root / "assets/rdata.bin").write_bytes(b"\x01" * 16)
    tbl = np.repeat(np.arange(128, dtype=np.uint8)[:, None], cmod._PLE_ROW_BYTES, axis=1)
    (root / "assets/host_tables/0000.bin").write_bytes(tbl.tobytes())
    for k, v in (
        ("_PLE_TABLE_ROWS", 128),
        ("_GDN_CONV_BYTES", 64),
        ("_GDN_REC_BYTES", 64),
        ("_KV_CACHE_BYTES", 64),
        ("_PLE_STATE_BYTES", 64),
        ("_MAX_WORKSPACE_BYTES", 64),
        ("_MAX_BLOCK_LOCAL_BYTES", 64),
    ):
        monkeypatch.setattr(cmod, k, v)
    box, calls = [], []

    class FakeLib:
        def __init__(self, path: Path, **kw) -> None:
            assert kw["expected_arguments"] == 16 and kw["abi_version"] == 1
            self.rows = next(r for r, rel in cmod._BUCKET_PATHS if path == root / rel)

        def launch(self, arg_ptrs: tuple[int, ...], stream: int) -> None:
            b, r = box[0], self.rows
            assert (len(arg_ptrs), stream, b._qsl.tolist(), b._slot_mapping[0]) == (16, 0, [0, r], b._seq_lens[0])
            calls.append(
                (
                    r,
                    int(b._seq_lens[0]),
                    b._input_ids[:r].tolist(),
                    b._ple_rows[:r].copy(),
                    b._ple_table_rows[: r * cmod._PLE_HEADS].copy(),
                )
            )
            b._states[0][0] = b._states[1][0] = b._states[2][0] = b._states[3][0] = 7
            b._logits_np[0, 0], b._next_token[0] = 3.5, 11

    monkeypatch.setattr(cmod, "_CppPackageLibrary", FakeLib)
    box.append(backend := cmod.CixBackend(root))
    request.addfinalizer(backend.close)
    return backend, calls, np


def test_decode_prefill_limits_rewind_reset(cix_env, monkeypatch: pytest.MonkeyPatch) -> None:
    b, calls, _ = cix_env
    b.prefill(range(681))
    b.append(42)
    assert [(c[0], c[1]) for c in calls] == [(512, 0), (128, 512), (32, 640), (8, 672), (1, 680), (1, 681)]
    assert b.length == 682 and calls[-1][2] == [42]
    pytest.raises(ValueError, b.prefill, [])
    pytest.raises(ValueError, b.prefill, [1] * (b.capacity - b.length + 1))
    b.rewind(682)
    b.rewind(9)
    assert b.length == 9 and [(c[0], c[2]) for c in calls[6:]] == [(8, list(range(8))), (1, [8])]
    pytest.raises(ValueError, b.rewind, 10)
    monkeypatch.setattr(b, "capacity", b.length)
    pytest.raises(ValueError, b.append, 1)
    b.reset()
    assert b.length == 0 and all(not s.any() for s in b._states) and not b._logits_np.any() and b._next_token[0] == 0
    pytest.raises(RuntimeError, b.sample)


def test_ple_local_indices_hash_and_eos(cix_env) -> None:
    b, calls, np = cix_env
    offs = np.arange(0, 64, 8, dtype=np.uint8)
    b.prefill([2, 9, 4, 6, 1, 2, 3, 5])
    assert np.array_equal(calls[-1][3], np.arange(128, dtype=np.int32).reshape(8, 16))
    g = calls[-1][4].reshape(8, 16, 72)
    for i, (h2, h3) in ((0, (1, 4)), (1, (7, 2)), (2, (7, 2)), (3, (2, 7))):
        assert np.array_equal(g[i], np.repeat(np.r_[offs + h2, offs + 64 + h3][:, None], 72, axis=1))
    b.append(7)
    assert np.array_equal(calls[-1][3], np.arange(16, dtype=np.int32).reshape(1, 16))
    assert np.array_equal(calls[-1][4], np.repeat(np.r_[offs + 0, offs + 64 + 7][:, None], 72, axis=1))


def _make_stub_image(root: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    from flagmega.serving.cix import image as vmod

    files = {}
    for rel in sorted(vmod._REQUIRED_FILES):
        (p := root / rel).parent.mkdir(parents=True, exist_ok=True)
        files[rel] = {"nbytes": p.write_bytes(f"stub:{rel}\n".encode()), "sha256": vmod.hash_file(p)}
    (mp := root / vmod._MANIFEST_NAME).write_text(json.dumps({**vmod._EXPECTED_FIELDS, "files": files}), "utf-8")
    monkeypatch.setattr(vmod, "TRUSTED_PIN", pin := vmod.hash_file(mp))
    return pin


def test_cix_variant_strict_fields_and_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from flagmega.serving.cix import image as vmod
    from flagmega.serving import hub as hmod

    pin = _make_stub_image(root := tmp_path / "stub", monkeypatch)
    (empty := tmp_path / "empty").mkdir()
    kw = {"hardware": ("armv9-cix-p1",), "target": "cpu-aarch64", "quantization": "q4_0", "backend": "cpp"}
    assert hmod._verify_cix_variant(good := hmod.ArtifactVariant("cix", "main", **kw), root) == pin
    with pytest.raises(vmod.ArtifactError, match="cix-p1.json"):
        hmod._verify_cix_variant(good, empty)
    bad = [("backend", "triton"), ("hardware", ("armv9-cix-p1", "cpu")), ("hardware", ("x86_64",))]
    for k, val in (*bad, ("quantization", "q8_0"), ("target", "cpu")):
        with pytest.raises(vmod.ArtifactError, match="does not match"):
            hmod._verify_cix_variant(v := hmod.ArtifactVariant("cix", "main", **(kw | {k: val})), root)
        assert hmod._verify_cix_variant(v, empty) is None


def test_manager_never_loads_cix_on_verify_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from flagmega.serving.cix import backend as cmod
    from flagmega.serving.cix import image as vmod
    from flagmega.serving import manager as mmod

    pin = _make_stub_image(root := tmp_path / "mgr", monkeypatch)
    loaded: list[Path] = []
    monkeypatch.setattr(cmod, "CixBackend", lambda p: loaded.append(p) or ("stub", p))
    cfg = mmod.ServeConfig(SimpleNamespace(hardware="armv9-cix-p1", device="cpu", target="cpu-aarch64"))
    rec = SimpleNamespace(artifact_dir=root, backend="cpp", managed=True, digest=f"sha256:{pin}")
    assert mmod._default_backend_loader(rec, cfg) == ("stub", root) and loaded.pop() == root and not loaded
    for h, d, t in (("x86_64", "cpu", None), ("armv9-cix-p1", "cuda", None), ("armv9-cix-p1", "cpu", "cuda")):
        with pytest.raises(vmod.ArtifactError, match="armv9-cix-p1"):
            mmod._default_backend_loader(rec, mmod.ServeConfig(SimpleNamespace(hardware=h, device=d, target=t)))
    for match, mut in (
        ("integrity", lambda: (root / "assets/rdata.bin").write_bytes(b"X" * 22)),
        ("Untrusted", lambda: (root / vmod._MANIFEST_NAME).write_text("{}", "utf-8")),
        (None, lambda: (root / vmod._MANIFEST_NAME).unlink()),
    ):
        mut()
        with pytest.raises(vmod.ArtifactError, match=match):
            mmod._default_backend_loader(rec, cfg)
    assert not loaded


def test_cix_cross_thread_single_persistent_worker(cix_env, monkeypatch: pytest.MonkeyPatch) -> None:
    from flagmega.serving.cix import backend as cmod

    b, calls, _ = cix_env
    seen, callers = [], [threading.current_thread()]
    orig = (cls := cmod._CppPackageLibrary).launch
    monkeypatch.setattr(cls, "launch", lambda s, a, st: seen.append(threading.current_thread()) or orig(s, a, st))
    b.prefill([1, 2])
    for fn in (lambda: b.append(3), lambda: b.append(4), lambda: b.rewind(2)):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(lambda f: (callers.append(threading.current_thread()), f()), fn).result(timeout=10)
    assert b.length == 2 and len(set(callers)) == 4 and len(seen) == len(calls) == 6
    assert len(set(seen)) == 1 and seen[0] not in callers and seen[0].is_alive()
