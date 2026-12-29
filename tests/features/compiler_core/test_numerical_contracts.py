# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.hosting.commands import compile as commands
from flagmega import cli
from flagmega.errors import IRSchemaError
from flagmega.compiler.core.importer import VLLM_INDUCTOR_LEVEL3


def test_import_cli_dispatches_the_explicit_profile(monkeypatch, tmp_path):
    seen = []

    def imported(path, **kwargs):
        seen.append((path, kwargs))
        raise RuntimeError("import boundary reached")

    monkeypatch.setattr(commands, "import_model", imported)
    args = cli._parser().parse_args([
        "import", "--model", "checkpoint", "--full-model", "--numerical-profile", VLLM_INDUCTOR_LEVEL3, "--output",
        str(tmp_path / "imported.py")
    ])
    with pytest.raises(RuntimeError, match="import boundary reached"):
        cli._run(args)
    assert seen == [("checkpoint", {
        "revision": None, "numerical_profile": VLLM_INDUCTOR_LEVEL3, "max_num_seqs": None,
        "max_batched_tokens": None, "enable_shape_bucket": True, "entry": None,
    })]


def test_compile_cannot_silently_override_a_saved_contract(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(commands, "load_module",
                        lambda _: SimpleNamespace(metadata={"numerical_contract": VLLM_INDUCTOR_LEVEL3}))
    args = cli._parser().parse_args(
        ["compile", "--input", "edited.py", "--numerical-profile", "default", "--output",
         str(tmp_path / "artifact")])
    with pytest.raises(IRSchemaError, match="does not match"):
        cli._run(args)
