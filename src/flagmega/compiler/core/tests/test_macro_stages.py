# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.core.stages import builtin_stages


def test_public_pipeline_has_twelve_semantic_boundaries():
    stages = builtin_stages.stages
    assert [stage.name for stage in stages] == [
        "canonicalize", "refine-buckets", "rewrite-graph", "plan-layout", "distribute",
        "fuse-regions", "lower-tir", "schedule-kernels", "bufferize", "schedule-sync",
        "emit-code", "package",
    ]
    assert {stage.name for stage in stages if stage.selection_point} == {
        "plan-layout", "distribute", "fuse-regions", "schedule-kernels",
    }
