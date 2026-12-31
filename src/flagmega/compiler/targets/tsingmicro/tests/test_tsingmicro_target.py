# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.targets import get_target, target_names


def test_tsingmicro_target_is_registered():
    assert "tsingmicro-tx81" in target_names()
    target = get_target("tsingmicro-tx81")
    assert target.codegen_platform == "tsingmicro"
    assert target.codegen_architecture == "tx81"
    assert target.capability.tile_count == 16
    assert target.capability.pool_function_arguments is False


def test_tsingmicro_admits_ordinary_decode():
    target = get_target("tsingmicro-tx81")
    policy = target.execution_domain_policy
    assert policy is not None
    assert policy.target is target
