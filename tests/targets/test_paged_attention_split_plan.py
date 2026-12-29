# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler.targets.cpu.aarch64.target import CpuAarch64Target

# 16 query heads over 8 KV heads (GQA group 2), 32 pages of 256 tokens.
# 16 query heads over 16 KV heads (no group).


def test_cpu_worker_target_uses_single_block_distribution_by_default():
    target = CpuAarch64Target(
        execution_policy="cpu-worker/v1", worker_count=4
    )

    assert target.distribution_policy.placements(None) == (
        fm.Placement((1, 1), "yx", "bb"),
    )


def test_switching_execution_policy_rebuilds_distribution_and_preserves_customization():
    emulated = CpuAarch64Target()
    worker = emulated.with_execution_policy("cpu-worker/v1", worker_count=4)

    assert emulated.distribution_policy.placements(None) == (
        fm.Placement((1, 1), "yx", "bb"),
    )
    assert worker.distribution_policy.placements(None) == (
        fm.Placement((1, 1), "yx", "bb"),
    )
    assert worker.bufferization_policy is emulated.bufferization_policy
    assert worker.packing_policy is emulated.packing_policy
