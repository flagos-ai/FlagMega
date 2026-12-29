# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The BF16 MMA variant has an explicit dtype and target contract."""

import pytest
from flagmega import ir as fm
from flagmega.compiler.targets import NvidiaSm90Target
from flagmega.compiler.targets.iluvatar.bi_v150.target import IluvatarBiV150Target
from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Target


def test_packed_mma_does_not_leak_into_corex_or_unsupported_nvidia_capabilities():
    identity = "tir.dense_matmul.packed_k_major_mma"
    assert identity not in {i.id for i in IluvatarBiV150Target().triton_implementation_model.implementations}
    implementation = NvidiaSm90Target().triton_implementation_model.implementation(identity)
    assert not NvidiaSm90Target().capability.missing(implementation.requires)
    assert NvidiaSm120Target().capability.missing(implementation.requires) == ("mma_v3", )
    assert "tir.dense_matmul.packed_k_major_threaded_fma" not in {
        i.id
        for i in IluvatarBiV150Target().triton_implementation_model.implementations
    }
