# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validation regression coverage."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pytest
from flagmega.errors import ArtifactError
from flagmega.serving.publish import publish_artifact_to_hub
from tests.serving.test_serve_export_and_publish import _create_minimal_serve_artifact


def test_cpp_serve_verify_hardening_and_host_staging_path_sanitization(tmp_path):
    from flagmega.artifacts.serve_package import (
        SERVE_ARTIFACT_SCHEMA,
        _sanitize_host_staging_tables,
        verify_serve_artifact,
    )

    # Host staging source paths must be stripped before export into serve_ir metadata.
    sanitized = _sanitize_host_staging_tables({
        "dimensions": {"vocab_size": 100},
        "sources": [{"path": "/private/build/host/engram.onnx"}],
        "tables": [{"host_dtype": "float32"}],
    })
    assert "/private/build/host" not in json.dumps(sanitized)
    assert sanitized["sources"] == [{"index": 0}]

    # Single-program C++ serve verification: .so hash checked even with verify_payloads=False,
    # missing library_sha256 rejected, tampered host_staging descriptor rejected via _validate_descriptor.
    root = tmp_path / "single-cpp"
    (root / "assets").mkdir(parents=True)
    so_bytes = b"\x7fELFsingle"
    rdata_bytes = b"\x05" * 128
    (root / "assets" / "libflagmega_generated.so").write_bytes(so_bytes)
    (root / "assets" / "rdata.bin").write_bytes(rdata_bytes)
    so_sha = hashlib.sha256(so_bytes).hexdigest()
    rdata_sha = hashlib.sha256(rdata_bytes).hexdigest()

    base_manifest = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": "amd-gfx1151",
        "codegen_backend": "cpp",
        "artifact_semantic_hash": "a" * 64,
        "semantic_hash": "b" * 64,
        "launch_contract_sha256": "c" * 64,
        "shared_readonly": {"dense_image": "assets/rdata.bin", "nbytes": len(rdata_bytes), "sha256": rdata_sha},
        "files": {
            "assets/libflagmega_generated.so": {"nbytes": len(so_bytes), "sha256": so_sha},
            "assets/rdata.bin": {"nbytes": len(rdata_bytes), "sha256": rdata_sha},
        },
        "codegen": {
            "kind": "cpp",
            "symbol": "entry",
            "library": "assets/libflagmega_generated.so",
            "library_sha256": so_sha,
            "runtime_binding": {},
        },
        "serve_ir": {
            "entry": "main",
            "semantic_hash": "b" * 64,
            "dialect": "tir",
            "stage": "bufferized_tir",
            "metadata": {},
            "function_map": {"main": {"parameters": [], "outputs": []}},
            "node_map": {},
        },
        "serve_plan": {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {"main": {"parameters": [], "outputs": []}},
            "memory_space_map": {},
            "zeroed_views": {},
            "external_buffers": {},
        },
    }
    (root / "artifact.json").write_text(json.dumps(base_manifest), encoding="utf-8")
    verify_serve_artifact(root, verify_payloads=True)

    # Missing library_sha256 must fail.
    bad_lib = json.loads(json.dumps(base_manifest))
    del bad_lib["codegen"]["library_sha256"]
    (root / "artifact.json").write_text(json.dumps(bad_lib), encoding="utf-8")
    with pytest.raises(ArtifactError, match="SHA-256"):
        verify_serve_artifact(root, verify_payloads=True)

    # Tampered host_staging with empty sources must fail _validate_descriptor.
    bad_hs = json.loads(json.dumps(base_manifest))
    bad_hs["host_staging"] = {"schema": "bad", "sources": [], "tables": []}
    (root / "artifact.json").write_text(json.dumps(bad_hs), encoding="utf-8")
    with pytest.raises(ArtifactError):
        verify_serve_artifact(root, verify_payloads=True)

    # Same-size tampered .so MUST be caught even when verify_payloads=False (trust_verified=False).
    (root / "artifact.json").write_text(json.dumps(base_manifest), encoding="utf-8")
    (root / "assets" / "libflagmega_generated.so").write_bytes(b"\x7fELFtamper")
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        verify_serve_artifact(root, verify_payloads=False, trust_verified=False)

    # Non-.so-named C++ libraries declared in codegen.library MUST also be hashed when verify_payloads=False.
    (root / "assets" / "libflagmega_generated.so.1").write_bytes(so_bytes)
    alt_manifest = json.loads(json.dumps(base_manifest))
    alt_manifest["codegen"]["library"] = "assets/libflagmega_generated.so.1"
    alt_manifest["files"] = {
        "assets/libflagmega_generated.so.1": {"nbytes": len(so_bytes), "sha256": so_sha},
        "assets/rdata.bin": {"nbytes": len(rdata_bytes), "sha256": rdata_sha},
    }
    (root / "artifact.json").write_text(json.dumps(alt_manifest), encoding="utf-8")
    verify_serve_artifact(root, verify_payloads=False, trust_verified=False)
    (root / "assets" / "libflagmega_generated.so.1").write_bytes(b"\x7fELFtamper")
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        verify_serve_artifact(root, verify_payloads=False, trust_verified=False)

    # cpp_programs schema, plan_sha256, entries, and entry_id/signature must match CppProgramLibrary.
    from flagmega.abi.native.program_abi import PROGRAM_SCHEMA, identity as program_identity

    (root / "assets" / "libflagmega_generated.so").write_bytes(so_bytes)
    bad_progs = json.loads(json.dumps(base_manifest))
    bad_progs["codegen"]["cpp_programs"] = {"schema": "bad-schema", "entries": []}
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="schema"):
        verify_serve_artifact(root, verify_payloads=True)
    bad_progs["codegen"]["cpp_programs"] = {
        "schema": PROGRAM_SCHEMA,
        "entries": [{"entry_id": 0, "signature": []}],
        "plan_sha256": "0" * 64,
    }
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="plan_sha256"):
        verify_serve_artifact(root, verify_payloads=True)
    empty_plan = {"schema": PROGRAM_SCHEMA, "entries": []}
    empty_plan["plan_sha256"] = program_identity(empty_plan)
    bad_progs["codegen"]["cpp_programs"] = empty_plan
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="entries"):
        verify_serve_artifact(root, verify_payloads=True)
    no_sig_plan = {"schema": PROGRAM_SCHEMA, "entries": [{"entry_id": 0}]}
    no_sig_plan["plan_sha256"] = program_identity(no_sig_plan)
    bad_progs["codegen"]["cpp_programs"] = no_sig_plan
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="signature"):
        verify_serve_artifact(root, verify_payloads=True)
    string_sig = {"schema": PROGRAM_SCHEMA, "entries": [{"entry_id": 0, "signature": "xy"}]}
    string_sig["plan_sha256"] = program_identity(string_sig)
    bad_progs["codegen"]["cpp_programs"] = string_sig
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="signature"):
        verify_serve_artifact(root, verify_payloads=True)
    valid_plan = {"schema": PROGRAM_SCHEMA, "entries": [{"entry_id": 0, "signature": []}]}
    valid_plan["plan_sha256"] = program_identity(valid_plan)
    bad_progs["codegen"]["cpp_programs"] = valid_plan
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    verify_serve_artifact(root, verify_payloads=True)

def test_cpp_bundle_runtime_uses_weakrefs_and_propagates_capture_graph():
    from dataclasses import dataclass
    import gc
    from types import SimpleNamespace
    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.programs.cpp_bundle_runtime import HostStagedCppBundleRuntime

    @dataclass
    class _FakeState:
        history: tuple = ()
        next_history: tuple = ()
        context: list = None
        length: int = 0
        kv_mapped_tokens: int = 0

        def __post_init__(self):
            if self.context is None:
                self.context = []

    calls = []

    class _FakeDecode:
        _capacity = 256
        _config = {"vocab_size": 32}
        device = "cpu"
        resource_report = None

        def create_state(self):
            return _FakeState()

        def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True, token_value=None):
            calls.append((capture_graph, token_value))

    rt = HostStagedCppBundleRuntime(
        Path("/tmp/fake"), {}, SimpleNamespace(), [(1, _FakeDecode())], leading_nbytes=4096,
    )
    rt._decode_input = SimpleNamespace(fill_=lambda tok: None)
    st = rt.create_state()
    assert id(st) in rt._decode_history_base
    rt.prefill_into(None, None, [7, 8], st, capture_graph=False)
    assert calls == [(False, 7), (False, 8)]
    calls.clear()
    st.length = 255
    with pytest.raises(RuntimeContractError, match="cache capacity"):
        rt.prefill_into(None, None, [7, 8], st)
    assert not calls
    assert st.length == 255
    st.length = 0
    for bad_token in (True, 1.5, -1, 32):
        with pytest.raises(RuntimeContractError, match="valid token IDs"):
            rt.prefill_into(None, None, [7, bad_token], st)
        assert not calls
    del st
    gc.collect()
    assert len(rt._decode_history_base) == 0

def test_publish_mirrors_root_config_json_on_main_branch(tmp_path, monkeypatch):
    import sys
    import types

    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    config_payload = '{"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe"}\n'
    (ckpt / "config.json").write_text(config_payload, encoding="utf-8")
    (ckpt / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (ckpt / "tokenizer_config.json").write_text('{"eos_token": "</s>"}\n', encoding="utf-8")

    staged_main_files: dict[str, bytes] = {}

    class _FakeHfApi:
        def __init__(self, *, endpoint=None, token=None):
            self.endpoint = endpoint
            self.token = token

        def create_repo(self, **kwargs):
            return None

        def repo_info(self, **kwargs):
            return types.SimpleNamespace(private=False)

        def create_branch(self, **kwargs):
            return None

        def list_repo_files(self, **kwargs):
            return []

        def upload_large_folder(self, **kwargs):
            return None

        def upload_folder(self, *, folder_path, revision, **kwargs):
            if revision == "main":
                root = Path(folder_path)
                for path in root.rglob("*"):
                    if path.is_file():
                        staged_main_files[path.relative_to(root).as_posix()] = path.read_bytes()

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi
    fake_hf.CommitOperationDelete = lambda **kwargs: kwargs
    fake_hf.hf_hub_download = lambda **kwargs: (_ for _ in ()).throw(FileNotFoundError("no prior index"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    res = publish_artifact_to_hub(
        art,
        repo_id="FlagRelease/TestModel",
        hardware="nvidia-rtx5060ti",
        quantization="nvfp4",
        checkpoint=ckpt,
        private=False,
        dry_run=False,
    )
    assert res.dry_run is False
    assert "tokenizer/config.json" in staged_main_files
    assert "config.json" in staged_main_files
    assert staged_main_files["config.json"] == staged_main_files["tokenizer/config.json"]

def test_serve_package_preserves_dflash2_metadata_and_rdata_weights():
    from flagmega.artifacts.serve_package import _SERVE_IR_METADATA_KEYS, ServeBufferPlanProxy
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    for key in (
        "prefill_tap_window",
        "prefill_taps_only",
        "verify_external_head",
        "dflash_head_key",
        "int8_head_weight_layout",
        "sm120_lazy_gdn_commit",
    ):
        assert key in _SERVE_IR_METADATA_KEYS

    plan = ServeBufferPlanProxy(
        {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {},
            "memory_space_map": {},
            "zeroed_views": {},
            "external_buffers": {},
            "rdata_weights": [
                {
                    "weight_key": "lm_head.weight.codes",
                    "storage": "rdata",
                    "alias": None,
                    "shape": [248320, 2048],
                    "strides": [2048, 1],
                    "dtype": "uint8",
                    "offset": 1024,
                    "nbytes": 248320 * 2048,
                }
            ],
        },
        expert_bank_data=None,
    )
    matches = [b for b in plan.buffers if b.weight_key == "lm_head.weight.codes" and b.storage == "rdata"]
    assert len(matches) == 1
    assert matches[0].shape == (248320, 2048)
    assert matches[0].offset == 1024
    assert matches[0].mem_span.nbytes == 248320 * 2048

    stub = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    stub._descriptors = {
        "prefill": {"serve_ir": {"metadata": {"prefill_tap_window": 2048, "prefill_taps_only": False}}}
    }
    stub._runtimes = {}
    assert stub._bucket_metadata("prefill")["prefill_tap_window"] == 2048
    assert stub._prefill_tap_rows(12360, "prefill") == 2048
