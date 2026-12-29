# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution policies for native NVIDIA decode candidates."""

from dataclasses import replace

from flagmega.compiler.core.passes.distributed.providers.elementwise import BroadcastCandidateProvider


class GqaDecodeDistribution(BroadcastCandidateProvider):
    def _enumerate_candidates(self, context):
        candidate, = super()._enumerate_candidates(context)
        layer, advance = (context.module.node_map[value].type for value in context.source_call.inputs[-2:])
        return (replace(candidate, input_types=(*candidate.input_types[:-2], layer, advance)),)
