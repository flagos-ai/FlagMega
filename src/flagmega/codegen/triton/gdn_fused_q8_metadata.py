# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Catalog entry for the two-launch SM120 GDN and Q8_1 region."""

from dataclasses import replace

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DType
from flagmega.ir.distributed_inference import tensor_of

WORKSPACES = {
    "normalized_qkv": (DType.FLOAT32, (10240,)),
    "beta": (DType.FLOAT32, (48,)),
    "gate": (DType.FLOAT32, (48,)),
    "done": (DType.INT32, (48,)),
    "core_scratch": (DType.FLOAT32, (48, 128)),
}

def workspaces_for(rows):
    return {name: (dtype, shape if rows == 1 or name == "done" else (rows, *shape))
            for name, (dtype, shape) in WORKSPACES.items()}


SM120_GDN_FUSED_Q8_IMPLEMENTATION = TritonImplementation(
    "tir.gdn_fused_q8.sm120_2launch_q8",
    "gdn_fused_q8",
    "sm120_2launch_q8",
    {"tile_state": (128, 8), "num_warps": 4, "maxnreg": 64},
    {"architecture": "sm120"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "launch_geometry": {"num_warps": (2, 4), "maxnreg": (64, 80)}},
)


# The RTX 5060 Ti sweeps qualified the prep and core geometries at every row count.
SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION = replace(
    SM120_GDN_FUSED_Q8_IMPLEMENTATION,
    id="tir.gdn_fused_q8.sm120_2launch_q8_m6",
    parameters={"tile_state": (128, 16), "num_warps": 4, "maxnreg": 128,
                "prep_grid": 68, "prep_num_warps": 4, "prep_maxnreg": 96,
                "unroll_m": True, "head_contiguous": False},
    facts={**SM120_GDN_FUSED_Q8_IMPLEMENTATION.facts,
           "launch_geometry": {"num_warps": (2, 4), "maxnreg": (64, 80, 96, 128)}},
)

class GdnFusedQ8CandidateProvider:
    op_names = frozenset({"nn.gdn_fused_q8"})

    def propose(self, node, context):
        from .candidates.core import TritonCandidateProposal

        rows = tensor_of(node.type.fields[0]).shape[0].fixed_value
        spec = SM120_GDN_FUSED_Q8_IMPLEMENTATION if rows == 1 else SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION
        implementation = context.implementation_model.implementation(spec.id)
        if implementation is None or context.codegen_backend not in (None, "triton"):
            return None
        candidate = context.configure_implementation(implementation)
        return TritonCandidateProposal((candidate,), candidate.id)


def distributed_provider():
    from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider

    return BroadcastCandidateProvider(GdnFusedQ8CandidateProvider.op_names)
