# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.stages import next_stage
from flagmega.targets import NvidiaSm90Target


class _Module(fm.Module):

    def __init__(self):
        super().__init__(dialect="nn", stage="distribute", entry="main")

    def forward(self):
        value = self.input("value", fm.tensor_type("bfloat16", [1, 16]))
        weight = self.input("weight", fm.tensor_type("bfloat16", [16]))
        bias = fm.F.builtin.splat_const(weight.type, 0.0, name="bias")
        stats = fm.F.nn.norm_stats(value, axis=-1, use_mean=False, name="stats")
        output = fm.F.nn.norm_apply(value, stats, weight, bias, axis=-1, epsilon=1e-6, use_mean=False,
                                    round_before_scale=True, name="output")
        self.function("main", (value, weight), (output, ))


def test_post_distribution_norm_fusion_is_a_named_dumpable_stage():
    stage = next_stage("distribute")
    assert stage is not None and stage.name == "fuse-regions"
    result = stage.run(_Module().build(), NvidiaSm90Target())
    assert result.stage == "fuse-regions"
    assert result.node_map["output"].op == "nn.rms_norm"
    assert next_stage(result.stage).name == "lower-tir"
