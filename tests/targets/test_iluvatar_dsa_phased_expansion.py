# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU compile, safeguard, and phase-expansion tests for BI-V150 phased DSA decode."""

from __future__ import annotations

from copy import deepcopy

import pytest

from flagmega.codegen.triton.programs.kernel_programs import _expand_phased_programs
from flagmega.codegen.triton.renderers.attention.dsa import (
    expand_corex_dsa_phases,
)
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


from tests.targets.test_iluvatar_dsa_decode_phased import (
    _valid_phased_raw_call,
)


def test_expand_corex_dsa_phases_rejects_invalid_launches():
    compiled, _ = _valid_phased_raw_call()
    descriptor = describe_tir_package(compiled, specialize_readonly_layout=True)
    call = next(item for item in descriptor["render_calls"] if item.get("corex_dsa_phased"))
    base_program = {
        "symbol": "flagmega_decode_program_0",
        "num_warps": 4,
        "grid": [1, 1, 1],
        "program_kind": "ordinary",
        "requires_grid_wide_sync": False,
        "entry_events": [{"kind": "tir.kernel_call", "call": call["call"], "barrier_before": False}],
        "render_calls": [call],
        "device_functions": [],
        "pipeline_schedule": None,
        "tasks_per_owner": 1,
    }
    base_launch = {
        "symbol": "flagmega_decode_program_0",
        "grid": [1, 1, 1],
        "num_warps": 4,
        "requires_grid_wide_sync": False,
        "program_kind": "ordinary",
        "calls": [call["call"]],
    }

    expanded = list(expand_corex_dsa_phases(deepcopy(base_program), deepcopy(base_launch)))
    assert len(expanded) == 3
    assert [launch["grid"] for _, launch in expanded] == [
        [16, 1, 1],
        [1056, 1, 1],
        [32, 1, 1],
    ]

    bad_cases = (
        ({}, {"requires_grid_wide_sync": True}),
        ({"grid": [16, 1, 1]}, {"grid": [16, 1, 1]}),
        ({"program_kind": "persistent"}, {"program_kind": "persistent"}),
        ({}, {"launch_recipe": TaskLaunchRecipe(16, 1, "ordinary").to_data()}),
        ({}, {"task_owner_partition": {"tasks_per_owner": 16, "owner_count": 1, "order": "owner-then-task"}}),
        ({"tasks_per_owner": 2}, {}),
        ({"entry_events": [{"kind": "tir.kernel_call", "call": call["call"], "barrier_before": True}]}, {}),
        ({"device_functions": [{"function": "helper"}]}, {}),
        ({"pipeline_schedule": {"stages": []}}, {}),
        (
            {
                "render_calls": [
                    {
                        **deepcopy(call),
                        "corex_dsa_phases": (
                            ("score", 66, 4),
                            ("stats", 16, 4),
                            ("pv", 1056, 4),
                            ("reduce", 32, 4),
                        ),
                    }
                ]
            },
            {},
        ),
        (
            {
                "render_calls": [
                    {
                        **deepcopy(call),
                        "corex_dsa_phases": (
                            ("score", 66, 4),
                            ("pv", 1056, 4),
                            ("reduce", 32, 4),
                        ),
                    }
                ]
            },
            {},
        ),
        (
            {
                "render_calls": [
                    {
                        **deepcopy(call),
                        "corex_dsa_phases": (
                            ("score", 16, 4),
                            ("pv", 2112, 4),
                            ("reduce", 64, 4),
                        ),
                    }
                ]
            },
            {},
        ),
        (
            {
                "render_calls": [
                    {
                        **deepcopy(call),
                        "corex_dsa_phases": (
                            ("score", 16, 4),
                            ("pv", 2112, 4),
                            ("reduce", 32, 4),
                        ),
                    }
                ]
            },
            {},
        ),
        (
            {
                "render_calls": [
                    {
                        **deepcopy(call),
                        "corex_dsa_phases": (
                            ("score", 16, 4),
                            ("pv", 1056, 4),
                            ("reduce", 64, 4),
                        ),
                    }
                ]
            },
            {},
        ),
        (
            {
                "render_calls": [
                    {
                        **deepcopy(call),
                        "corex_dsa_phases": (
                            ("score", 16, 4),
                            ("pv", 528, 4),
                            ("reduce", 32, 4),
                        ),
                    }
                ]
            },
            {},
        ),
        (
            {
                "render_calls": [
                    {
                        **deepcopy(call),
                        "corex_dsa_phases": (
                            ("score", 16, 4),
                            ("pv", 66, 4),
                            ("reduce", 32, 4),
                        ),
                    }
                ]
            },
            {},
        ),
        ({"render_calls": [{**deepcopy(call), "variant": "decode"}]}, {}),
        ({"render_calls": [{**deepcopy(call), "decode_schedule": "simt"}]}, {}),
    )
    for prog_override, launch_override in bad_cases:
        program = {**deepcopy(base_program), **prog_override}
        launch = {**deepcopy(base_launch), **launch_override}
        with pytest.raises(CodegenError):
            list(expand_corex_dsa_phases(program, launch))

    with pytest.raises(CodegenError):
        _expand_phased_programs(
            [deepcopy(base_program)],
            {"flagmega_decode_program_0": 0},
            compiled,
            [deepcopy(base_launch)],
            "bi_v150",
        )
