# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manifest regression coverage."""

from __future__ import annotations


import hashlib
import json
import pytest
from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact
from flagmega.errors import ArtifactError
from flagmega.serving.publish import publish_artifact_to_hub
from tests.serving.test_serve_export_and_publish import _add_host_embedding
from tests.serving.test_serve_export_and_publish import _create_minimal_serve_artifact


pytest_plugins = ("tests.serving.test_serve_export_and_publish",)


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

def test_verify_serve_artifact_rejects_speculation_without_verified_assets(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    manifest_path = art / "artifact.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["speculative_decoding"] = {
        "method": "dflash2",
        "config": "assets/speculative/config.json",
        "weights": "assets/speculative/model.safetensors",
        "vocab": "assets/speculative/draft_vocab.txt",
        "target_head": "assets/speculative/target_head.safetensors",
    }
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ArtifactError, match="speculative.*files"):
        verify_serve_artifact(art, trust_verified=True)

def test_serve_export_keeps_cold_weights_without_native_expert_source(exported_nvfp4_bank):
    manifest, _, _ = verify_serve_artifact(exported_nvfp4_bank)
    assert "host_kernels" not in manifest
    assert "assets/expert-bank/cold.bin" in manifest["files"]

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

@pytest.mark.parametrize("metadata", [
    {"quantization": "w8a16"},
    {"quantization": 4},
    {"numerical_contract": "qwen4-gguf-w4a16-g32"},
])
def test_publish_rejects_mislabeled_quantization_before_staging(tmp_path, monkeypatch, metadata):
    from flagmega.serving import publish

    manifest = {"target": "iluvatar-mr100", "buckets": [{"metadata": {}}, {"metadata": metadata}]}
    monkeypatch.setattr(publish, "read_artifact_manifest", lambda _: manifest)
    stage = tmp_path / "stage"
    with pytest.raises(ArtifactError, match="--quantization"):
        publish_artifact_to_hub(
            tmp_path / "artifact", repo_id="FlagRelease/TestModel", hardware="iluvatar-mr100",
            quantization="bf16", staging_dir=stage, dry_run=True,
        )
    assert not stage.exists()

def test_publish_checks_top_level_and_bucket_quantization():
    from flagmega.serving.publish import _check_quantization

    manifest = {
        "metadata": {"quantization": "W4A16"},
        "buckets": [{"metadata": {"numerical_contract": "qwen4-gguf-w4a16-g32+bf16-routed-moe"}}],
    }
    _check_quantization(manifest, "w4a16")
    manifest["metadata"]["quantization"] = "bf16"
    with pytest.raises(ArtifactError, match="--quantization"):
        _check_quantization(manifest, "w4a16")

@pytest.mark.parametrize("space, view", [("unknown", [0, 1]), ("workspace", [-1, 1]), ("workspace", [0, 0])])
def test_invalid_zeroed_views(space, view):
    from flagmega.artifacts.serve_package import ServeBufferPlanProxy

    plan = {
        "memory_space_map": {"workspace": {"kind": "global", "allocation_scope": "function"}},
        "zeroed_views": {space: [view]},
    }
    with pytest.raises(ArtifactError, match="zeroed_views"):
        ServeBufferPlanProxy(plan, expert_bank_data=None)

def test_verify_and_publish_cpp_multi_program_serve_bundle(cpp_serve_bundle):
    from flagmega.artifacts.reader import VerifiedCppProgramBundle

    root, manifest = cpp_serve_bundle
    p4096 = manifest["programs"][1]
    (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="missing its host_staging descriptor"):
        verify_serve_artifact(root, verify_payloads=True)
    _add_host_embedding(manifest, root)
    pool = {"storage": "workspace", "nbytes": 8192, "scope_nbytes": 4096, "scope_count": 2}
    p4096["codegen"]["runtime_binding"]["pools"] = [pool]
    for offset, count in ((4096, 2), (4080, 2), (0, 3)):
        pool["scope_count"] = count
        p4096["serve_plan"]["zeroed_views"] = {"workspace": [[offset, 64]]}
        (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ArtifactError, match="zeroed_views"):
            verify_serve_artifact(root, verify_payloads=True)
    pool["scope_count"] = 2
    p4096["serve_plan"]["zeroed_views"] = {"workspace": [[4032, 64]]}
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
    assert res.export.file_count == 7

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

def test_serve_explicit_cpp_bundle_replaces_registered_alias(tmp_path, cpp_serve_bundle, monkeypatch):
    from shutil import copytree

    from flagmega import cli
    from flagmega.serving import server
    from flagmega.serving.hardware import resolve_hardware
    from flagmega.serving.store import ModelStore

    old, manifest = cpp_serve_bundle
    _add_host_embedding(manifest, old)
    (old / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    new = tmp_path / "new-bundle"
    copytree(old, new)
    store = ModelStore(tmp_path / "models")
    profile = resolve_hardware(hardware="amd-ryzen-ai-max-395")
    store.register_local(old, name="qwen4-amd", profile=profile)
    served_paths = []

    class _Server:
        def __init__(self, address, manager, *, default_model):
            self.server_address = address
            served_paths.append(manager.store.get_model(default_model).artifact_dir)

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(server, "OllamaServer", _Server)
    assert cli.main([
        "serve", str(new), "--hardware", profile.hardware, "--models-dir", str(store.root),
        "--name", "qwen4-amd", "--no-preload",
    ]) == 0
    assert served_paths == [new]
    assert store.get_model("qwen4-amd").artifact_dir == new

def test_export_serve_extends_json_bundle_with_compiled_metadata(tmp_path, cpp_serve_bundle, monkeypatch, capsys):
    from copy import deepcopy

    from flagmega import cli
    from flagmega.artifacts.rdata import RDATA_INDEX_SCHEMA_V2
    from flagmega.artifacts.serve_package import ServeIRModuleProxy
    from flagmega.serving import serve_export

    root, manifest = cpp_serve_bundle
    _add_host_embedding(manifest, root)
    for entry in manifest["programs"]:
        entry["serve_ir"]["metadata"]["host_staging_tables"] = {"tables": [{"shape": [1, 32]}]}
    (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")

    source = tmp_path / "compiled-prefill"
    assets = source / "assets"
    assets.mkdir(parents=True)
    leading = (root / manifest["shared_leading_rdata"]["path"]).read_bytes()
    payload = leading + b"private tail"
    (assets / "rdata.bin").write_bytes(payload)
    (assets / "rdata.index.json").write_text(json.dumps({
        "schema": RDATA_INDEX_SCHEMA_V2, "image": "rdata.bin", "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(), "entries": [],
    }), encoding="utf-8")
    (source / "kernel.so").write_bytes(b"\x7fELF_S256")
    prefill = deepcopy(manifest["programs"][1])
    prefill["codegen"] = {**prefill["codegen"], "library": "kernel.so",
                         "library_sha256": hashlib.sha256(b"\x7fELF_S256").hexdigest()}
    prefill["host_staging"] = manifest["host_staging"]
    ir = prefill["serve_ir"]
    ir["metadata"].update(tokens_per_call=256, ple_layer_ids=(1,),
                          host_staging_tables={"tables": ({"shape": (1, 32)},)})
    ir["node_map"]["p0"]["type"]["shape"][0]["value"] = 256
    ir["node_map"]["token_embedding_row"]["type"]["shape"][0]["value"] = 256
    module = ServeIRModuleProxy(ir, prefill["serve_plan"])

    read_artifact = serve_export._read_artifact

    def read(path, **kwargs):
        if path == source:
            return prefill, module, None
        return read_artifact(path, **kwargs)

    # Provide the canonical IR and buffer plan without compiling a HIP library on the test host.
    monkeypatch.setattr(serve_export, "_read_artifact", read)
    monkeypatch.setattr(serve_export, "_resolve_bucket_facts", lambda *args, **kwargs: {})
    monkeypatch.setattr("flagmega.artifacts.serving.serve_program.verify_buffer_plan", lambda _: module.serve_buffer_plan)
    output = tmp_path / "extended"
    args = ["artifact", "export-serve", str(root), "--prefill-artifact", str(source),
            "--output", str(output), "--json"]
    assert cli.main(args) == 0, capsys.readouterr()
    _, _, bundle = verify_serve_artifact(output)
    assert [program.tokens for program in bundle.programs] == [1, 256, 4096]
    assert (output / "programs/s256/rdata_tail.bin").read_bytes() == b"private tail"
    assert (output / "assets/rdata_leading.bin").read_bytes() == leading

    capsys.readouterr()
    module.metadata["ple_layer_ids"] = (2,)
    assert cli.main(args) == 50
    assert "metadata 'ple_layer_ids'" in json.loads(capsys.readouterr().out)["error"]["message"]
    _, _, bundle = verify_serve_artifact(output)
    assert [program.tokens for program in bundle.programs] == [1, 256, 4096]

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
