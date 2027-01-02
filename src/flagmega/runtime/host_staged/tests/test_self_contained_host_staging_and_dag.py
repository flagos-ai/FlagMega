# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Relocatable host lookup tables and device-specific DAG admission."""

import shutil
import subprocess
import sys
import pytest


def _artifact_cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", "flagmega", *map(str, args), "--json"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr

@pytest.fixture(name="host_staged_artifact")
def host_staged_artifact(tmp_path):
    return _build_host_staged_artifact(tmp_path)


def _build_host_staged_artifact(tmp_path, *, placement=None):
    pytest.importorskip("gguf")
    from tests.integration.qwen4.gguf_fixture import build_split_checkpoint

    source = tmp_path / "source_ckpt"
    source.mkdir()
    shards, _, _ = build_split_checkpoint(source, finite_weights=True)
    artifact = tmp_path / "built_artifact"
    placement_args = () if placement is None else ("--placement", placement)
    _artifact_cli("compile", "--model", shards[0], "--full-model", "--target", "nvidia-sm90", *placement_args,
                  "--emit-executable", "--no-rdata-cache", "--output", artifact)
    _artifact_cli("artifact", "verify", artifact)
    return source, artifact

def _relocate(source, artifact):
    relocated = artifact.rename(artifact.with_name("relocated_artifact"))
    shutil.rmtree(source)
    _artifact_cli("artifact", "verify", relocated)
    return relocated

def _decode_host_staged_artifact(artifact):
    import torch
    from flagmega.runtime import load

    with load(artifact, device="cuda:0") as runtime:
        state = runtime.create_state()
        logits, next_token = runtime.create_outputs()
        tokens = [torch.tensor([token], device="cuda:0", dtype=torch.int32) for token in (1, 2, 0)]
        runtime.prepare(tokens[0], state, logits=logits, next_token=next_token)
        results = []
        for step, token in enumerate(tokens):
            runtime.run_into(logits, next_token, token, state)
            assert torch.isfinite(logits).all(), f"Nonfinite logits at decode step {step}"
            results.append((logits.cpu(), next_token.cpu()))
        return results
