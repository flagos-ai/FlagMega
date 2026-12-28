# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.passes.graph.tensor.fuse_regions import FusionPolicy, FusionScore, fuse_regions
from flagmega.contracts.fusion_policy import (
    FUSION_TUNING_FILE_ENV,
    FUSION_TUNING_SCHEMA,
    FusionProfile,
    FusionRule,
    FusionTuningTable,
    default_fusion_tuning_table,
)

__all__ = [
    "FUSION_TUNING_FILE_ENV",
    "FUSION_TUNING_SCHEMA",
    "FusionPolicy",
    "FusionProfile",
    "FusionRule",
    "FusionScore",
    "FusionTuningTable",
    "default_fusion_tuning_table",
    "fuse_regions",
]
