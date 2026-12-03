# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 implementation of the ordered K256 router projection."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.fp32_router_logits import Fp32RouterLogits

from .core import TritonCandidateProposal


FAMILY = "fp32_router_logits"
SM120_IMPLEMENTATION = TritonImplementation(
    "tir.fp32_router_logits.row_k256_v1",
    FAMILY,
    "row_k256_v1",
    {"tile_n": 1, "num_warps": 4, "tile_k": 256, "enable_fp_fusion": False},
    {"architecture": "sm120"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)


class Fp32RouterLogitsCandidateProvider:
    op_names = frozenset({Fp32RouterLogits.op_name})

    def propose(self, node, context):
        matches = context.implementations(FAMILY, architecture="sm120")
        if len(matches) != 1:
            raise CodegenError("FP32 router logits require one SM120 native implementation.")
        candidate = context.configure_implementation(matches[0])
        return TritonCandidateProposal((candidate,), candidate.id)
