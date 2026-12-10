# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries and launch geometry for SM120 GQA decode."""

from dataclasses import asdict, dataclass, replace

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir.distributed_inference import tensor_of

SM120_GQA_DECODE_IMPLEMENTATION = TritonImplementation(
    "tir.gqa_decode_attn.sm120_fused",
    "gqa_decode_attn",
    "sm120_fused",
    {
        "block_n": 16,
        "num_warps": 4,
        "num_stages": 1,
        "issue_v_with_k": False,
        "maxnreg": None,
        "clamped_tiles": False,
    },
    {"architecture": "sm120", "query_heads": 24, "kv_heads": 4, "head_dim": 256, "block_size": 256},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0, "program_kind": "ordinary"},
)

SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION = replace(
    SM120_GQA_DECODE_IMPLEMENTATION, id="tir.gqa_decode_attn.sm120_fused_m", parameters={},
)


@dataclass(frozen=True)
class MultiRowDecodeConfig:
    heads_per_cta: int
    rows_per_cta: int
    num_warps: int
    kv_unroll: int
    num_stages: int = 1
    issue_v_with_k: bool = False
    q_in_bf16: bool = True
    maxnreg: int | None = None
    clamped_tiles: bool = False

    @property
    def block_n(self):
        return self.num_warps * self.kv_unroll


# Fastest qualified configurations on an RTX 5060 Ti, with a 96-token prefix.
MULTIROW_CONFIGS = {
    2: MultiRowDecodeConfig(2, 1, 4, 4),
    3: MultiRowDecodeConfig(2, 1, 4, 4),
    4: MultiRowDecodeConfig(3, 1, 4, 4),
    5: MultiRowDecodeConfig(2, 1, 4, 4, issue_v_with_k=True),
    6: MultiRowDecodeConfig(2, 1, 4, 4, q_in_bf16=False, clamped_tiles=True),
}


class GqaDecodeCandidateProvider:
    op_names = frozenset({"nn.gqa_decode_attn"})

    def propose(self, node, context):
        from .candidates.core import TritonCandidateProposal

        rows = tensor_of(context.module.node_map[node.inputs[0]].type).shape[0].fixed_value
        spec = SM120_GQA_DECODE_IMPLEMENTATION if rows == 1 else SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION
        implementation = context.implementation_model.implementation(spec.id)
        if implementation is None or context.codegen_backend not in (None, "triton"):
            return None
        config = MULTIROW_CONFIGS.get(rows)
        parameters = None if config is None else {**asdict(config), "block_n": config.block_n}
        candidate = context.configure_implementation(implementation, semantic_parameters=parameters)
        return TritonCandidateProposal((candidate,), candidate.id)


def distributed_provider():
    from dataclasses import replace
    from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider

    class GqaDecodeDistribution(BroadcastCandidateProvider):
        def _enumerate_candidates(self, context):
            candidate, = super()._enumerate_candidates(context)
            layer, advance = (context.module.node_map[value].type for value in context.source_call.inputs[-2:])
            return (replace(candidate, input_types=(*candidate.input_types[:-2], layer, advance)),)

    return GqaDecodeDistribution(GqaDecodeCandidateProvider.op_names)
