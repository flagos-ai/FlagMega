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
