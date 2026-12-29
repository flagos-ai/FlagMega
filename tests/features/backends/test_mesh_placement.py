# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from tests.compiler_host import layout_before_distribution
from flagmega.compiler import Compiler
from flagmega.compiler.models.qwen3 import import_qwen3_model
from flagmega.compiler.core.options import CompileOptions, parse_placement
from flagmega.compiler.targets.amd.gfx1100.target import AmdGfx1100Target
from flagmega.compiler.targets.amd.gfx1201.target import AmdGfx1201Target

RDNA_TARGETS = [AmdGfx1100Target, AmdGfx1201Target]

pytest.importorskip("torch")

from tests.integration.qwen3.helpers import full_checkpoint_wmma  # noqa: E402

DEFAULT = fm.Placement((8, 16), "yx", "bb")
WIDE = fm.Placement((8, 24), "yx", "bb")


@pytest.mark.parametrize("target_type", RDNA_TARGETS)
def test_rdna_targets_keep_the_default_mesh(target_type):
    assert target_type().options.placements == (DEFAULT, )


@pytest.mark.parametrize("target_type", RDNA_TARGETS)
def test_rdna_with_placement_only_changes_the_mesh(target_type):
    base = target_type()
    wide = base.with_placement(WIDE)
    assert type(wide) is target_type
    assert wide.options.placements == (WIDE, )
    assert base.options.placements == (DEFAULT, )
    assert (wide.name, wide.policy_version, wide.codegen_architecture) == (base.name, base.policy_version,
                                                                            base.codegen_architecture)
    assert wide.triton_implementation_model == base.triton_implementation_model
    assert {field: getattr(wide.options, field)
            for field in vars(wide.options) if field != "placements"} == {
                field: getattr(base.options, field)
                for field in vars(base.options) if field != "placements"
            }
    with pytest.raises(TypeError):
        base.with_placement("yx=8x24/bb")


def test_cli_placement_reaches_the_rdna_target():
    options = CompileOptions(target="amd-gfx1100", placement=parse_placement("yx=8x24/bb"))
    assert Compiler(options).target.options.placements == (WIDE, )
    assert Compiler(CompileOptions(target="amd-gfx1100")).target.options.placements == (
        DEFAULT, )
