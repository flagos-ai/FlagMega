# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The in-place checkpoint CLI path uses the orthogonal Qwen4 decoder."""

import pytest

from flagmega.cli import main as cli_main
from flagmega.compiler.core.importer.tests.test_qwen4_partition import qwen4_gguf  # noqa: F401


@pytest.mark.full_model
def test_cli_import_and_compile_in_place_gguf_qwen4(tmp_path, qwen4_gguf):  # noqa: F811
    imported_ir = tmp_path / "qwen4_imported.py"
    assert cli_main([
        "import", "--model", str(qwen4_gguf), "--full-model", "--in-place-gguf",
        "--output", str(imported_ir), "--json",
    ]) == 0
    assert cli_main([
        "verify", str(imported_ir), "--expect-stage", "imported", "--expect-dialect", "high_level", "--json",
    ]) == 0

    artifact = tmp_path / "qwen4_artifact"
    assert cli_main([
        "compile", "--model", str(qwen4_gguf), "--full-model", "--in-place-gguf",
        "--target", "nvidia-sm120", "--placement", "x=1/b", "--output", str(artifact), "--json",
    ]) == 0
    assert cli_main(["artifact", "verify", str(artifact), "--json"]) == 0
