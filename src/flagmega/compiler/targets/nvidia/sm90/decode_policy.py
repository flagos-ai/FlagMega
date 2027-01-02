# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper execution-domain policies for single-token decode."""

from dataclasses import replace

from flagmega.compiler.core.passes.distributed.search.independent_task_domain import (
    lower_ordinary_decode,
    supports_ordinary_dense_decode,
)
from flagmega.compiler.core.targets.graph_policies import FttExecutionDomainPolicy
from flagmega.ir import DType, logical_type
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh, with_execution_mesh
from flagmega.ir.schemas.shape_bucket import BINDING_KEY
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

_LOCAL_DECODE_OPS = ELEMENTWISE_OP_NAMES | {
    "math.reduce_sum", "math.signed_root_sigmoid", "nn.rms_norm", "nn.update_paged_attention_kv_cache",
    "tensors.broadcast_to", "tensors.concat", "tensors.pad", "tensors.permute", "tensors.repack", "tensors.slice",
}


class Sm90ExecutionDomainPolicy(FttExecutionDomainPolicy):
    def prepare_quantized_decode_owners(self, module):
        """Keep adjacent GGUF decode operations in one ordinary CTA after task assignment."""
        if not self.supports_iq4_xs_decode(module):
            return module
        owner = ExecutionMesh.fixed(1)
        target_capability = self.target.capability
        binding = module.metadata.get(BINDING_KEY)
        prefer_pdl = (
            target_capability.supports_pdl and target_capability.compute_capability[0] >= 9
            and (binding is None or binding.get("is_static_point") is True)
        )
        metadata = (
            {**module.metadata, "kernel_program_kind": "ordinary", "prefer_static_pdl": True}
            if prefer_pdl else module.metadata
        )
        return replace(module, metadata=metadata, nodes=tuple(
            with_execution_mesh(replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"}), owner)
            if (node.op in _LOCAL_DECODE_OPS and effective_execution_mesh(module, node) is None
                and node.metadata.get("kernel_program_kind") is None)
            else node
            for node in module.nodes
        ))

    def supports_iq4_xs_decode(self, module) -> bool:
        return self.supports_quantized_expert_decode(module, weight_encoding="iq4_xs") or (
            self.admits_quantized_expert_decode(module) and any(
                node.op == "tensors.concat" and node.metadata.get("q8_routed_candidate") for node in module.nodes
            )
        )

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
        kinds = () if catalog is None else catalog.supported_fusion_kinds(self.target.hardware)
        if "paired_dense_glu" in kinds:
            from flagmega.compiler.ops.fused.dense.fuse_paired_dense_glu import preserve_paired_dense_glu_epilogues

            module = preserve_paired_dense_glu_epilogues(module, rms_glu="rms_paired_dense_glu" in kinds)
        if "dense_projection_residual" in kinds:
            from flagmega.compiler.ops.fused.dense.fuse_dense_residual import preserve_dense_projection_residuals

            module = preserve_dense_projection_residuals(module)
        if "rms_dense_logits_argmax" in kinds:
            from flagmega.compiler.ops.fused.dense.fuse_rms_logits_argmax import (
                preserve_rms_dense_logits_argmax,
            )

            module = preserve_rms_dense_logits_argmax(module)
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
