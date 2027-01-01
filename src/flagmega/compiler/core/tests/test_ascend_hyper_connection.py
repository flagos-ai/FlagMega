# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify Ascend HC formation, package structure and device numerics."""

import json
import subprocess
import sys
from types import SimpleNamespace
import pytest

from flagmega import ir
from flagmega.compiler.models.qwen4_moe.decoder import hyper_inject


TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"


def _cli(*args):
    result = subprocess.run([sys.executable, "-m", "flagmega", *map(str, args), "--json"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def _injection_module():
    class Injection(ir.Module):
        def forward(self):
            streams = self.input("streams", ir.tensor_type("float32", (1, 8192)))
            value = self.input("value", ir.tensor_type("float32", (1, 2048)))
            gate = self.input("gate", ir.tensor_type("float32", (1, 4)))
            result = hyper_inject(streams, value, gate, SimpleNamespace(hc_count=4, hidden_size=2048))
            self.function("main", (streams, value, gate), (result,))

    return Injection(dialect="high_level", stage="refine-buckets", entry="main").build()


@pytest.mark.parametrize(("target_name", "expected"), [(TARGET, "sharded_view"), ("nvidia-sm90", "sharded_view")])
def test_stream_parameter_reshard_regroups_unit_block_axes(target_name, expected):
    from flagmega.compiler.core.passes.distributed.materialize.realization import (
        DistributedReshardRealization,
        DistributedReshardRealizationContext,
        DistributedReshardSourceKind,
        DistributedReshardUsageKind,
    )
    from flagmega.compiler.targets import get_target

    tensor = ir.tensor_type("float32", (1, 8192))
    policies = (ir.SBP.broadcast(),) * 2
    source = ir.DistributedType(tensor, policies, ir.Placement((1, 1), "yx", "bb"))
    destination = ir.DistributedType(tensor, policies, ir.Placement((1,), "a", "b"))
    context = DistributedReshardRealizationContext(source, destination, DistributedReshardSourceKind.FUNCTION_PARAMETER,
                                                   DistributedReshardUsageKind.INTERNAL)
    policy = get_target(target_name).distributed_reshard_realization_policy()
    assert policy.classify(context) is DistributedReshardRealization(expected)
