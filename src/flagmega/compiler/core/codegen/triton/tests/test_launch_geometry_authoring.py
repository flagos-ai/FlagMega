# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-kernel launch geometry selection over a fixed data distribution."""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.errors import IRVerificationError
from flagmega.compiler.core.selection import apply_plan, override_plan

from flagmega.compiler.core.codegen.triton.tests.test_launch_geometry_selection import (
    _annotate_candidate_parameters, _dynamic_projection_module,
    _author_launch_point, _kernel, _lower, _point, _projection_module, _propose, _target,
)


def test_selected_launch_geometry_does_not_change_data_ownership():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(num_warps=8, base_candidate=default), ))
    base = _dynamic_projection_module()
    module = replace(
        base,
        metadata={
            **base.metadata,
            "auto_distribution": {
                "placement": fm.Placement((8, 16), "yx", "bb").to_data()
            },
        },
    )
    proposed = _propose(target, module)
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    default_lowered = _lower(target, proposed)
    selected_lowered = _lower(target, selected)

    assert (selected_lowered.metadata["tir_distribution"]
            == default_lowered.metadata["tir_distribution"])
    assert (_kernel(selected_lowered, "result").attrs["parameters"]["distribution"]
            == _kernel(default_lowered, "result").attrs["parameters"]["distribution"])


def test_an_authored_geometry_is_selected_and_applied():
    target = _target()
    proposed = _propose(target, _projection_module())
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(
        proposed, "tir.result", tir_point.default_candidate, {"compute_num_warps": 8})
    geometry = fm.LaunchGeometry(num_warps=16, base_candidate=tir_point.default_candidate)
    proposed = _author_launch_point(proposed, "result", "authored.warps-16", geometry)

    selected = apply_plan(
        proposed, override_plan(proposed, (("launch.result", "authored.warps-16"), )))

    lowered = _lower(target, selected)

    assert _kernel(lowered, "result").metadata["kernel_num_warps"] == 16


def test_an_authored_warp_count_below_the_candidate_minimum_is_rejected():
    target = _target()
    proposed = _propose(target, _projection_module())
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(
        proposed, "tir.result", tir_point.default_candidate, {"compute_num_warps": 8})
    geometry = fm.LaunchGeometry(num_warps=4, base_candidate=tir_point.default_candidate)
    proposed = _author_launch_point(proposed, "result", "authored.warps-4", geometry)

    selected = apply_plan(
        proposed, override_plan(proposed, (("launch.result", "authored.warps-4"), )))

    with pytest.raises(IRVerificationError, match="below the 8 required"):
        _lower(target, selected)
