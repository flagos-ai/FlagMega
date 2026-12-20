# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for opt-in fast loading of already-verified local artifacts."""

from __future__ import annotations

import inspect
import json
import shutil
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.artifacts import reader as artifact_reader
from flagmega.artifacts import verify_artifact
from flagmega.errors import ArtifactError
from flagmega.runtime import load as runtime_load
from flagmega.runtime.core import loader as runtime_loader
from flagmega.serving import chat_cli
from flagmega.serving.backend import ArtifactBackend
from tests.artifacts.test_multi_bucket_artifact_v3 import compiled_buckets, multi_bucket_artifact  # noqa: F401


def _copy_artifact(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    for path in dst.rglob("*"):
        if path.is_file():
            path.chmod(0o644)
    return dst


def test_fast_load_skips_redundant_source_rerender_but_enforces_sizes(multi_bucket_artifact, monkeypatch, tmp_path):  # noqa: F811
    artifact, _, _ = multi_bucket_artifact
    copy = _copy_artifact(artifact, tmp_path / "trusted")

    def forbid(*args, **kwargs):
        raise AssertionError("Redundant verification step ran during trust_verified=True load")

    monkeypatch.setattr(artifact_reader, "verify_triton_source", forbid)
    monkeypatch.setattr(artifact_reader, "text_source", forbid)
    monkeypatch.setattr(artifact_reader, "describe_execution_package", forbid)

    runtime = runtime_load(copy, device=None, trust_verified=True)
    try:
        assert tuple(runtime.bucket_ids) == ("decode", "small", "medium")
        assert getattr(runtime, "_trust_verified", False) is True
        for bucket_id in runtime.bucket_ids:
            assert getattr(runtime.bucket_runtime(bucket_id), "_trust_verified", False) is True
    finally:
        runtime.close()

    # Truncating a referenced program file must still be rejected by size check.
    broken = _copy_artifact(artifact, tmp_path / "truncated_program")
    program = next((broken / "programs").glob("*.py"))
    program.write_bytes(program.read_bytes()[:-1])
    with pytest.raises(ArtifactError, match="size does not match"):
        runtime_load(broken, device=None, trust_verified=True)

    # Removing a referenced file must still be rejected.
    missing = _copy_artifact(artifact, tmp_path / "missing_rdata")
    (missing / "assets" / "rdata.bin").unlink()
    with pytest.raises(ArtifactError, match="missing"):
        runtime_load(missing, device=None, trust_verified=True)


def test_default_load_and_verify_artifact_still_detect_byte_corruption(multi_bucket_artifact, tmp_path):  # noqa: F811
    artifact, _, _ = multi_bucket_artifact

    # Same-size 1-byte flip in a generated program file must fail strict verify and default load.
    tampered_prog = _copy_artifact(artifact, tmp_path / "tampered_program")
    program = next((tampered_prog / "programs").glob("*.py"))
    raw = bytearray(program.read_bytes())
    raw[-1] = ord(" ") if raw[-1] != ord(" ") else ord("\n")
    program.write_bytes(bytes(raw))

    with pytest.raises(ArtifactError, match="hash does not match"):
        verify_artifact(tampered_prog)
    with pytest.raises(ArtifactError, match="hash does not match"):
        runtime_load(tampered_prog, device=None)

    # Same-size 1-byte flip in a non-zero rdata payload file must fail verify_artifact.
    tampered_rdata = _copy_artifact(artifact, tmp_path / "tampered_rdata")
    rdata_index = json.loads((tampered_rdata / "assets" / "rdata.index.json").read_text())
    sources = rdata_index.get("sources") or []
    target_bin = (
        tampered_rdata / "assets" / sources[0]["path"]
        if sources
        else tampered_rdata / "assets" / "rdata.bin"
    )
    raw_rdata = bytearray(target_bin.read_bytes())
    raw_rdata[0] ^= 0xFF
    target_bin.write_bytes(bytes(raw_rdata))
    with pytest.raises(ArtifactError):
        verify_artifact(tampered_rdata)


def test_fast_getsourcelines_and_bytecode_cache_match_exact_source(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    source = tmp_path / "sample_kernel.py"
    code_v1 = (
        "def dec(fn):\n"
        "    return fn\n\n"
        "@dec\n"
        "def kernel_a(x, y):\n"
        '    """Docstring\n'
        "    spanning lines.\n"
        '    """\n'
        "    total = (\n"
        "        x\n"
        "        + y\n"
        "    )\n"
        "    return total\n\n"
        "def helper_b(z):\n"
        "    return z + 1\n"
    )
    source.write_text(code_v1, encoding="utf-8")

    # Baseline import without fast hook.
    base_mod = runtime_loader._import_source(source, "_test_base_mod")
    expected_a = inspect.getsourcelines(base_mod.kernel_a)
    expected_b = inspect.getsourcelines(base_mod.helper_b)

    # Fast import + bytecode cache write, then bytecode cache hit.
    with runtime_loader._fast_program_source_lines() as registered:
        fast_mod_1 = runtime_loader._import_source(
            source, "_test_fast_mod_1", registered_lines=registered, use_bytecode_cache=True,
        )
        got_a_1 = inspect.getsourcelines(fast_mod_1.kernel_a)
        got_b_1 = inspect.getsourcelines(fast_mod_1.helper_b)
        fast_mod_2 = runtime_loader._import_source(
            source, "_test_fast_mod_2", registered_lines=registered, use_bytecode_cache=True,
        )
        got_a_2 = inspect.getsourcelines(fast_mod_2.kernel_a)

    assert got_a_1 == expected_a
    assert got_b_1 == expected_b
    assert got_a_2 == expected_a
    assert fast_mod_1.kernel_a(3, 4) == 7
    assert fast_mod_2.kernel_a(3, 4) == 7

    # Modifying the file must miss the old bytecode cache entry and compile updated code.
    source.write_text(code_v1.replace("return total", "return total * 2"), encoding="utf-8")
    with runtime_loader._fast_program_source_lines() as registered:
        fast_mod_3 = runtime_loader._import_source(
            source, "_test_fast_mod_3", registered_lines=registered, use_bytecode_cache=True,
        )
    assert fast_mod_3.kernel_a(3, 4) == 14


def test_chat_cli_fast_load_flag_and_backend_forwarding(monkeypatch, tmp_path, capsys):
    seen_load_kwargs = []
    fake_backend = SimpleNamespace(
        load_ms=12.5,
        prepare_ms=3.5,
        vocab_size=32,
        num_layers=1,
        capacity=16,
        supports_incremental_prefill=False,
        supports_prefix_reuse=False,
        info=lambda: {"gpu": "test gpu"},
        close=lambda: None,
        reset=lambda: None,
    )

    def fake_backend_load(artifact, **kwargs):
        seen_load_kwargs.append((artifact, kwargs))
        return fake_backend

    class Tokenizer:
        chat_template = "test"

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2]

        def decode(self, tokens, **kwargs):
            return "ok"

    monkeypatch.setattr(ArtifactBackend, "load", classmethod(lambda cls, artifact, **kw: fake_backend_load(artifact, **kw)))
    monkeypatch.setattr(chat_cli, "load_tokenizer", lambda *args: (Tokenizer(), ()))
    monkeypatch.setattr("sys.stdin", StringIO("/exit\n"))

    metrics = tmp_path / "fast_load.jsonl"
    rc = chat_cli.main([
        "--artifact", "art", "--checkpoint", "ckpt", "--fast-load", "--metrics-file", str(metrics),
    ])
    assert rc == 0
    assert seen_load_kwargs[-1][1].get("trust_verified") is True
    record = json.loads(metrics.read_text().splitlines()[0])
    assert record["trust_verified"] is True
    assert "fast-load" in capsys.readouterr().err


def test_artifact_backend_load_forwards_trust_verified(monkeypatch):
    calls = []

    def fake_runtime_load(artifact, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("stop-after-load")

    monkeypatch.setattr("flagmega.runtime.load", fake_runtime_load)
    with pytest.raises(RuntimeError, match="stop-after-load"):
        ArtifactBackend.load("art", device="cpu", trust_verified=False)
    with pytest.raises(RuntimeError, match="stop-after-load"):
        ArtifactBackend.load("art", device="cpu", trust_verified=True)
    assert "trust_verified" not in calls[0]
    assert calls[1]["trust_verified"] is True
