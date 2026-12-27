# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pytest

from flagmega.errors import ArtifactError
from flagmega.serving.store import ModelStore
from tests.serving.test_hub_and_store import (
    HUB_INDEX_SCHEMA,
    HuggingFaceHubClient,
    _collect_repo_bytes,
    _make_tokenizer_dir,
    _start_mock_hub_server,
    resolve_hardware,
)

pytest_plugins = ("tests.serving.test_arm_ggml",)

REPO_ID = "flagos/cix-q4"
VARIANT_REV = "armv9-cix-p1-q4-0"


def _start_cix_hub(tmp_path: Path, bundle_root: Path):
    main_root = tmp_path / "hub_main"
    _make_tokenizer_dir(main_root / "tokenizer")
    (main_root / "README.md").write_text("# CIX FlagMega\n", encoding="utf-8")
    index = {
        "schema": HUB_INDEX_SCHEMA,
        "model": "CIX-Test",
        "default_tokenizer_path": "tokenizer",
        "variants": [
            {
                "id": VARIANT_REV,
                "target": "cpu-aarch64",
                "hardware": ["armv9-cix-p1"],
                "backend": "arm-ggml",
                "quantization": "q4_0",
                "revision": VARIANT_REV,
            }
        ],
    }
    (main_root / "flagmega-hub.json").write_text(json.dumps(index), encoding="utf-8")
    return _start_mock_hub_server({
        (REPO_ID, "main"): _collect_repo_bytes(main_root),
        (REPO_ID, VARIANT_REV): _collect_repo_bytes(bundle_root),
    })


def _pull_cix(store: ModelStore, base_url: str):
    client = HuggingFaceHubClient(endpoint=base_url)
    profile = resolve_hardware(hardware="armv9-cix-p1", device="cpu")
    return store.pull_model(REPO_ID, profile, client=client)


def test_cix_hub_pull_verifies_and_registers_managed_arm_ggml(bundle, tmp_path, monkeypatch):
    root, gguf, _, pin = bundle
    monkeypatch.setenv("FLAGMEGA_ARM_GGUF", str(gguf))
    monkeypatch.setenv("FLAGMEGA_ARM_MANIFEST_SHA256", pin)

    server, base_url, requests = _start_cix_hub(tmp_path, root)
    try:
        entry = _pull_cix(ModelStore(tmp_path / "models"), base_url)
    finally:
        server.shutdown()
        server.server_close()

    assert requests
    assert entry.managed is True
    assert entry.backend == "arm-ggml"
    assert entry.digest == f"sha256:{pin}"
    assert entry.quantization == "q4_0"


def test_cix_hub_pull_rejects_bad_pin(bundle, tmp_path, monkeypatch):
    root, gguf, _, pin = bundle
    bad_pin = ("0" if not pin.startswith("0") else "1") * 64
    monkeypatch.setenv("FLAGMEGA_ARM_GGUF", str(gguf))
    monkeypatch.setenv("FLAGMEGA_ARM_MANIFEST_SHA256", bad_pin)

    server, base_url, _ = _start_cix_hub(tmp_path, root)
    try:
        with pytest.raises(ArtifactError):
            _pull_cix(ModelStore(tmp_path / "models"), base_url)
    finally:
        server.shutdown()
        server.server_close()
