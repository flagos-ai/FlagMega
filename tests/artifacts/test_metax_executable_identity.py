# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError
from flagmega.options import CompileOptions

from .helpers import make_add_module


@pytest.mark.parametrize("built, relabelled", [("nvidia-sm90", "metax-c550"), ("metax-c550", "nvidia-sm90")])
def test_executable_cannot_switch_to_or_from_maca_without_recompiling(tmp_path, built, relabelled):
    module = Compiler(CompileOptions(target=built)).compile(make_add_module()).module
    out = tmp_path / "artifact"
    with pytest.raises(ArtifactError, match="does not match the compiled IR target"):
        write_artifact(module, out, target=relabelled, emit_executable=True)
    assert not out.exists()
    write_artifact(module, out, target=built, emit_executable=True)
    manifest, loaded = load_artifact(out)
    assert loaded.semantic_hash == module.semantic_hash
    manifest["target"] = relabelled
    (out / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="does not match the compiled IR target"):
        load_artifact(out)
