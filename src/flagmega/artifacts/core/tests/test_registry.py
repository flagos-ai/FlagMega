# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for artifacts core extension registries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flagmega.artifacts.core.manifest import (
    ArtifactSection,
    record_section,
    verify_sections,
)
from flagmega.artifacts.core.registry import (
    DEFAULT_ARTIFACT_FORMATS,
    DEFAULT_SECTION_VERIFIERS,
    DEFAULT_SERVE_ASSETS,
    DEFAULT_SERVE_BACKENDS,
    ArtifactFormatRegistry,
    SectionVerifierRegistry,
    ServeAssetPlugin,
    ServeAssetRegistry,
    ServeBackendPlugin,
    ServeBackendRegistry,
)
from flagmega.errors import ArtifactError


def test_section_verifier_registry_dispatches_custom_kind(tmp_path: Path):
    payload = tmp_path / "custom.bin"
    payload.write_bytes(b"hello-custom")
    expected_digest = "a" * 64
    section = record_section(
        tmp_path,
        payload,
        name="custom.blob",
        kind="custom.blob/v1",
        known_sha256=expected_digest,
        known_nbytes=len(b"hello-custom"),
    )
    called: list[tuple[Path, str]] = []

    def verify_custom(path: Path, entry: ArtifactSection) -> None:
        called.append((path, entry.name))
        if entry.sha256 != expected_digest:
            raise ArtifactError("bad custom digest")

    registry = SectionVerifierRegistry()
    registry.register("custom.blob/v1", verify_custom)
    verify_sections(tmp_path, (section,), verifiers=registry)
    assert called == [(payload, "custom.blob")]

    bad = ArtifactSection(
        name=section.name,
        kind=section.kind,
        path=section.path,
        nbytes=section.nbytes,
        sha256="b" * 64,
    )
    with pytest.raises(ArtifactError, match="bad custom digest"):
        verify_sections(tmp_path, (bad,), verifiers=registry)


def test_artifact_format_registry_dispatches_custom_schema(tmp_path: Path):
    (tmp_path / "artifact.json").write_text(
        json.dumps({"schema": "flagmega.custom-format/v1", "payload": 42}),
        encoding="utf-8",
    )
    registry = ArtifactFormatRegistry()
    registry.register(
        "flagmega.custom-format/v1",
        lambda root, manifest, verify_payload, _reuse, _bundle: (
            dict(manifest),
            f"loaded:{root.name}:{verify_payload}",
            None,
        ),
    )
    handler = registry.get("flagmega.custom-format/v1")
    assert handler is not None
    manifest = json.loads((tmp_path / "artifact.json").read_text(encoding="utf-8"))
    out_manifest, out_value, _ = handler(tmp_path, manifest, False, False, None)
    assert out_manifest["payload"] == 42
    assert out_value == f"loaded:{tmp_path.name}:False"
    assert registry.get("flagmega.unknown/v1") is None


def test_serve_backend_and_asset_registries_support_custom_plugins():
    backends = ServeBackendRegistry()
    plugin = ServeBackendPlugin(
        backend="custom-backend",
        copy_binary_assets=lambda *_args, **_kwargs: {},
        always_hash_files=lambda _manifest: frozenset(),
        required_files=lambda _manifest: (),
        verify_layout=lambda *_args, **_kwargs: ({}, None, None),
    )
    backends.register(plugin)
    assert backends.get("custom-backend") is plugin
    assert backends.backends == ("custom-backend",)

    assets = ServeAssetRegistry()
    asset_plugin = ServeAssetPlugin(
        name="custom-asset",
        required_files=lambda _manifest: ("assets/custom.bin",),
    )
    assets.register(asset_plugin)
    assert assets.all_plugins() == (asset_plugin,)
    assert assets.collect_required_files({}) == ("assets/custom.bin",)


def test_default_registries_have_builtin_registrations():
    import flagmega.artifacts  # noqa: F401 - triggers built-in plugin registrations

    assert DEFAULT_SECTION_VERIFIERS.get("rdata.image/v2") is not None
    assert DEFAULT_SECTION_VERIFIERS.get("rdata.image/v3") is not None
    assert DEFAULT_ARTIFACT_FORMATS.get("flagmega.serve-artifact/v1") is not None
    assert set(DEFAULT_SERVE_BACKENDS.backends) >= {"triton", "cpp"}
    assert any(plugin.name == "dflash2" for plugin in DEFAULT_SERVE_ASSETS.all_plugins())


def test_constant_materializer_protocol_injection(monkeypatch):
    from flagmega.artifacts.readonly import materialize
    from flagmega.contracts import evaluator as evaluator_contracts

    calls: list[tuple[str, tuple]] = []

    class FakeMaterializer:
        def iter_numpy_constant_assets(self, *args, **kwargs):
            calls.append(("iter", args))
            return [("w", b"1")]

        def materialize_numpy_recipe(self, *args, **kwargs):
            calls.append(("recipe", args))
            return {"out": b"2"}

        def create_numpy_storage_reader(self):
            calls.append(("reader", ()))
            return "fake-reader"

        def replay_parameter_bank_field(self, checkpoint, buffer, module):
            calls.append(("replay", (checkpoint, buffer, module)))
            return "fake-tensor"

        def quantize_int8_blocks(self, values, scale_dtype, scheme):
            calls.append(("quantize", (values, scale_dtype, scheme)))
            return ("codes", "scales")

    monkeypatch.setattr(evaluator_contracts, "_constant_materializer_loader", FakeMaterializer)
    assert materialize.iter_numpy_materialized_constant_assets("m", "c") == [("w", b"1")]
    assert materialize.materialize_numpy_recipe("r", "c") == {"out": b"2"}
    assert materialize.create_numpy_storage_reader() == "fake-reader"
    assert materialize._replay_bank_field("c", "b", "m") == "fake-tensor"
    assert evaluator_contracts.load_constant_materializer().quantize_int8_blocks("v", "f16", "ggml_q8_0") == (
        "codes",
        "scales",
    )
    assert [name for name, _ in calls] == ["iter", "recipe", "reader", "replay", "quantize"]
