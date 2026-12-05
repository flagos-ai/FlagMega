# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A target name keeps its default graph backend; the other one is explicit."""

import pytest

from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.targets import get_target, target_backend_of

DEFAULTS = {
    "nvidia-sm90": "ftt",
    "nvidia-sm120": "ntt",
    "iluvatar-bi-v150": "ftt",
    "amd-gfx1100": "ftt",
    "amd-gfx1201": "ftt",
}


@pytest.mark.parametrize("name,default", sorted(DEFAULTS.items()))
def test_default_backend_is_unchanged(name, default):
    assert target_backend_of(get_target(name)) == default
    assert get_target(name, default) is get_target(name)


@pytest.mark.parametrize("name,default", sorted(DEFAULTS.items()))
def test_explicit_backend_selects_the_same_named_variant(name, default):
    other = "ntt" if default == "ftt" else "ftt"
    variant = get_target(name, other)
    assert variant.name == name
    assert target_backend_of(variant) == other
    assert variant.codegen_platform == get_target(name).codegen_platform
    assert variant.codegen_architecture == get_target(name).codegen_architecture
    # Built once, then reused like the registered defaults.
    assert get_target(name, other) is variant


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="target_backend"):
        CompileOptions(target="amd-gfx1100", target_backend="cpp")
    with pytest.raises(ValueError, match="Unknown FlagMega target"):
        get_target("amd-gfx9999", "ntt")


@pytest.mark.parametrize("backend", ["ftt", "ntt"])
def test_compiler_binds_the_requested_backend(backend):
    compiler = Compiler(CompileOptions(target="amd-gfx1201", target_backend=backend))
    assert target_backend_of(compiler.target) == backend
    assert compiler.target.name == "amd-gfx1201"


def test_cli_accepts_target_backend():
    from flagmega.cli import _options, _parser

    command = ["compile", "--input", "model.py", "--output", "out.py", "--target", "amd-gfx1100"]
    args = _parser().parse_args([*command, "--target-backend", "ntt"])
    assert _options(args).target_backend == "ntt"
    args = _parser().parse_args(command)
    assert _options(args).target_backend is None


def _glu_checkpoint(tmp_path):
    from tests.codegen.triton.kernels.block_fp8.test_amd_native_gguf_gemv import _glu
    from flagmega.ir import emit_module

    return emit_module(_glu("IQ4_XS", 64, 512), tmp_path / "imported.py")


def _cli(*arguments):
    import contextlib
    import io
    import json

    from flagmega.cli import main

    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        code = main([*map(str, arguments), "--json"])
    return code, json.loads(stream.getvalue())


def _distributed(tmp_path, backend):
    imported = _glu_checkpoint(tmp_path)
    code, report = _cli("compile", "--input", imported, "--target", "amd-gfx1201", "--target-backend", backend,
                        "--stop-after", "auto-distributed", "--output", tmp_path / f"distributed-{backend}")
    assert code == 0, report
    return _checkpoint(report)


def _checkpoint(report):
    from pathlib import Path

    output = Path(report["outputs"][0])
    return output / "ir" / "final.py" if output.is_dir() else output


def test_a_non_default_backend_is_recorded_in_the_checkpoint(tmp_path):
    from flagmega.ir import load_module
    from flagmega.stages import checkpoint_graph_backend

    assert checkpoint_graph_backend(load_module(_distributed(tmp_path, "ntt"))) == "ntt"
    # The default backend leaves the IR (and its semantic hash) unchanged.
    assert checkpoint_graph_backend(load_module(_distributed(tmp_path, "ftt"))) is None


def test_resume_inherits_the_checkpoint_backend(tmp_path):
    from flagmega.ir import load_module

    distributed = _distributed(tmp_path, "ntt")
    code, report = _cli("resume", "--input", distributed, "--target", "amd-gfx1201", "--output", tmp_path / "resumed")
    assert code == 0, report
    assert load_module(_checkpoint(report)).metadata["target_backend"] == "pyntt"


@pytest.mark.parametrize("saved,override", [("ntt", "ftt"), ("ftt", "ntt")])
def test_resume_rejects_a_conflicting_backend(tmp_path, saved, override):
    distributed = _distributed(tmp_path, saved)
    code, report = _cli("resume", "--input", distributed, "--target", "amd-gfx1201", "--target-backend", override,
                        "--output", tmp_path / "resumed")
    assert code != 0
    assert f"--target-backend {saved}" in report["error"]["message"]


def test_a_stage_rejects_a_conflicting_backend(tmp_path):
    from flagmega.errors import StageError
    from flagmega.ir import load_module

    module = load_module(_distributed(tmp_path, "ntt"))
    with pytest.raises(StageError, match="--target-backend ntt"):
        Compiler(CompileOptions(target="amd-gfx1201")).compile(module)
