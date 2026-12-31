# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from flagmega import cli, emit_module, load
from flagmega.artifacts.core.manifest import ARTIFACT_SCHEMA, record_section, verify_sections
from flagmega.artifacts.package.contracts import ARTIFACT_VERSION
from flagmega.artifacts.package.reader import load_artifact
from flagmega.artifacts.package.writer import write_artifact
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError

from .helpers import make_add_module


def _write(tmp_path, *, executable: bool = False):
    module = Compiler().compile(make_add_module()).module
    root = write_artifact(
        module,
        tmp_path / "artifact",
        target="nvidia-sm90",
        emit_executable=executable,
    )
    return root, module


def _manifest(root):
    return json.loads((root / "artifact.json").read_text(encoding="utf-8"))


def _replace_manifest(root, manifest):
    (root / "artifact.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_v2_manifest_indexes_ir_sections_and_runtime_abi(tmp_path):
    root, module = _write(tmp_path)
    manifest, loaded = load_artifact(root)

    assert manifest["flagmega_artifact_version"] == ARTIFACT_VERSION == 2
    assert manifest["schema"] == ARTIFACT_SCHEMA
    assert {value["name"] for value in manifest["sections"]} == {"ir.python", "ir.text"}
    assert manifest["abi"]["entry"] == "main"
    assert manifest["abi"]["functions"][0]["parameters"][0]["type"]["kind"] == "tensor"
    assert loaded.semantic_hash == module.semantic_hash


def test_manifest_rejects_tampered_section_before_loading_python(tmp_path):
    root, _ = _write(tmp_path)
    (root / "ir" / "final.py").write_text("raise AssertionError('must not execute')\n", encoding="utf-8")

    with pytest.raises(ArtifactError, match="ir.python.*(size|hash)"):
        load_artifact(root)


def test_manifest_rejects_path_escape(tmp_path):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    manifest["sections"][0]["path"] = "../outside.py"
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="safe relative path"):
        load_artifact(root)


def test_manifest_abi_is_verified_independently_of_section_hashes(tmp_path):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    manifest["abi"]["functions"][0]["parameters"][0]["name"] = "forged"
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="runtime ABI"):
        load_artifact(root)


def test_executable_codegen_descriptor_must_match_source_section(tmp_path):
    root, _ = _write(tmp_path, executable=True)
    assert not (root / "generated_kernels.py").exists()
    manifest = _manifest(root)
    assert "source" not in manifest["codegen"]
    assert "codegen.source" not in {section["name"] for section in manifest["sections"]}
    manifest["codegen"]["program_sources"][0]["source_sha256"] = "0" * 64
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="program source descriptor"):
        load_artifact(root)


def test_triton_artifact_rejects_aggregated_codegen_source(tmp_path):
    root, _ = _write(tmp_path, executable=True)
    manifest = _manifest(root)
    aggregated = root / "generated_kernels.py"
    aggregated.write_text("# legacy aggregated file\n", encoding="utf-8")
    section = record_section(root, aggregated, name="codegen.source", kind="codegen.triton-python/v1")
    manifest["sections"].append(section.to_data())
    manifest["codegen"]["source"] = "generated_kernels.py"
    manifest["codegen"]["source_sha256"] = section.sha256
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="split program_sources"):
        load_artifact(root)


def test_resume_source_only_artifact_verifies_generated_source(tmp_path, capsys):
    _, module = _write(tmp_path)
    checkpoint = emit_module(module, tmp_path / "source.py")
    output = tmp_path / "source-only"
    assert cli.main([
        "resume", "--input", str(checkpoint), "--target", "nvidia-sm90", "--emit-source",
        "--output", str(output), "--json",
    ]) == 0, capsys.readouterr().out
    manifest, restored = load_artifact(output)
    assert restored.semantic_hash == module.semantic_hash
    assert manifest["status"] == "compiler_ir"
    assert manifest["codegen"] is None and manifest["rdata"] is None
    assert not (output / "generated_kernels.py").exists()

    source, = (section for section in manifest["sections"] if section["name"].startswith("codegen.program."))
    path = output / source["path"]
    path.write_bytes(path.read_bytes() + b"# tampered\n")
    assert cli.main(["artifact", "verify", str(output), "--json"]) == 50


def test_v1_artifact_is_rejected(tmp_path):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    assert manifest["flagmega_artifact_version"] == 2
    manifest["flagmega_artifact_version"] = 1
    manifest.pop("schema")
    manifest.pop("sections")
    manifest.pop("abi")
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="Unsupported FlagMega artifact version"):
        load_artifact(root)
    assert cli.main(["artifact", "verify", str(root), "--json"]) == 50


def test_section_hashing_streams_instead_of_using_read_bytes(tmp_path, monkeypatch):
    root = tmp_path / "artifact"
    root.mkdir()
    payload = root / "payload.bin"
    payload.write_bytes(b"stream me")

    def reject_unbounded_read_bytes(_path):
        raise AssertionError("section hashing must use bounded streaming reads")

    monkeypatch.setattr(Path, "read_bytes", reject_unbounded_read_bytes)
    section = record_section(root, payload, name="payload", kind="test/v1")
    verify_sections(root, (section, ))

    assert section.nbytes == len(b"stream me")


def test_record_section_accepts_a_producer_digest_without_rehashing(tmp_path, monkeypatch):
    root = tmp_path / "artifact"
    root.mkdir()
    payload = root / "payload.bin"
    payload.write_bytes(b"producer-owned digest")

    import flagmega.artifacts.core.manifest as manifest_module

    monkeypatch.setattr(
        manifest_module,
        "hash_file",
        lambda _path: (_ for _ in ()).throw(AssertionError("must not rehash")),
    )
    section = record_section(
        root,
        payload,
        name="payload",
        kind="test/v1",
        known_nbytes=payload.stat().st_size,
        known_sha256="0" * 64,
    )

    assert section.sha256 == "0" * 64


def test_deferred_section_hash_still_checks_size(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    payload = root / "payload.bin"
    payload.write_bytes(b"original")
    section = record_section(root, payload, name="payload", kind="test/v1")
    payload.write_bytes(b"changed!")

    verify_sections(root, (section, ), defer_hashes=frozenset({"payload"}))
    payload.write_bytes(b"wrong size")
    with pytest.raises(ArtifactError, match="size"):
        verify_sections(root, (section, ), defer_hashes=frozenset({"payload"}))


@pytest.mark.parametrize("status", [["executable"], {"bad": 1}])
def test_verify_invalid_status_has_artifact_exit_code(tmp_path, capsys, status):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    manifest["status"] = status
    _replace_manifest(root, manifest)

    exit_code = cli.main(["artifact", "verify", str(root), "--json"])
    error = json.loads(capsys.readouterr().out)["error"]
    assert exit_code == 50, error
    assert error["code"] == "artifact_error"
    assert "Unsupported artifact status" in error["message"]


@pytest.mark.parametrize("retired_paths", [False, True])
def test_triton_artifact_imports_require_canonical_jit_helpers(tmp_path, capsys, retired_paths):
    from triton.runtime.jit import JITFunction

    root, _ = _write(tmp_path, executable=True)
    manifest = _manifest(root)
    codegen = manifest["codegen"]
    helpers = (
        ("ggml_quantization", "portable.ggml_dequant_gpu", "q8_1_quantize"),
    )
    prefix = (
        "flagmega.compiler.core.codegen.triton."
        if retired_paths
        else "flagmega.compiler.core.codegen.triton.kernels._shared.jit."
    )
    imports = "".join(
        f"from {prefix}{legacy if retired_paths else canonical} import {name}\n"
        for legacy, canonical, name in helpers
    )
    records = codegen["program_sources"]
    assert len(records) == 1
    [record] = records
    program = root / record["source"]
    program.write_text(program.read_text() + "\n" + imports)
    section = record_section(
        root, program, name=f"codegen.program.{record['symbol']}", kind="codegen.triton-program/v1",
    )
    manifest["sections"] = [
        item for item in manifest["sections"] if item["name"] != section.name
    ] + [section.to_data()]
    record["source_sha256"] = section.sha256
    _replace_manifest(root, manifest)

    assert cli.main(["artifact", "verify", str(root), "--json"]) == 0, capsys.readouterr().out
    if retired_paths:
        with pytest.raises(ArtifactError, match="Cannot import generated kernel source") as error:
            load(root)
        assert isinstance(error.value.__cause__, ModuleNotFoundError)
        return
    generated = load(root).kernel
    assert isinstance(generated, JITFunction)
    for _, canonical, name in helpers:
        symbol = getattr(importlib.import_module(prefix + canonical), name)
        assert isinstance(symbol, JITFunction)
        assert generated.fn.__globals__[name] is symbol
