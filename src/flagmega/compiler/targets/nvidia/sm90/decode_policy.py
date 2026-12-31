# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper execution-domain policy for ordinary BF16 decode."""

from dataclasses import replace

from flagmega.compiler.core.passes.distributed.search.independent_task_domain import (
    lower_ordinary_decode,
    supports_ordinary_dense_decode,
)
from flagmega.compiler.core.targets.graph_policies import FttExecutionDomainPolicy
from flagmega.ir import DType, logical_type
from flagmega.ir.schemas.shape_bucket import BINDING_KEY
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type


class Sm90ExecutionDomainPolicy(FttExecutionDomainPolicy):
    def prepare_ordinary_decode_graph(self, module):
        if not self._supports_pdl_decode(module):
            return super().prepare_ordinary_decode_graph(module)
        module = lower_ordinary_decode(
            module,
            admit=lambda graph: supports_ordinary_dense_decode(graph, self.target, allow_singleton_ragged=True),
            allow_singleton_ragged=True,
        )
        if not module.metadata.get("single_gpu_ordinary_decode"):
            return module
        catalog = self.target.implementation_catalog()
        kind = "paired_dense_glu"
        if catalog is not None and kind in catalog.supported_fusion_kinds(self.target.hardware):
            from flagmega.compiler.ops.fused.fuse_paired_dense_glu import preserve_paired_dense_glu_epilogues

            module = preserve_paired_dense_glu_epilogues(module)
        return replace(module, metadata={**module.metadata, "nvidia_pdl": True})

    def _supports_pdl_decode(self, module):
        target = self.target
        if (target.codegen_backend not in (None, "triton")
                or not target.capability.supports_pdl or target._explicit_placement
                or target.capability.compute_capability[0] < 9
                or module.metadata.get("numerical_contract") is not None
                or module.metadata.get(BINDING_KEY, {}).get("is_static_point") is not True):
            return False
        # Head-wise normalization requires a separate distribution contract.
        if any(node.op == "nn.rms_norm" and logical_type(node.type).rank > 2 for node in module.nodes):
            return False
        attentions = tuple(node for node in module.nodes if node.op == "nn.paged_attention")
        if not attentions or not any(node.op == "nn.greedy_sample" for node in module.nodes):
            return False
        for attention in attentions:
            if len(attention.inputs) != 3:
                return False
            cache = paged_attention_state_config_from_type(logical_type(module.node_map[attention.inputs[1]].type))
            if (not cache.is_singleton_ragged or cache.cache_dtype != DType.BFLOAT16
                    or cache.pooled_ratio is not None or cache.head_dim < 64):
                return False
        return True
