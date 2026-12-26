# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Types."""

from dataclasses import replace

from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_STAGES
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh

_STANDALONE_MESHES = {
    "nn.swiglu_block_scaled_matmul": ExecutionMesh.dynamic(),

    # Routed kernels choose their own CTA grids and address one shared buffer per tensor.
    **dict.fromkeys(ROUTED_STAGES, ExecutionMesh.dynamic()),
}
_ATTENTION_FAMILIES = {
    "nn.dsa_paged_attention": "dsa_paged_attention",
    "nn.dsa_paged_attention_gated": "dsa_paged_attention",
    "nn.rms_norm_rope": "rms_norm_rope",
}
_ROW_TASK_FAMILIES = {
    "math.block_scaled_matmul": "block_fp8",
    "nn.gated_block_scaled_matmul": "gated_block_fp8",
    "nn.interleaved_projection": "interleaved_projection",
}
_ROW_TASK_MODES = {
    "IQ4_XS": "ggml_q8_1_fp32",
    "Q4_0X8": "ggml_q8_1",
    "Q4_K": "ggml_q8_1",
    "Q5_K": "ggml_q8_1_ds4",
    "Q6_K": "ggml_q8_1",
}


def _row_task_mode(attrs):
    """Return whether the activation form has a row-task kernel for this weight encoding."""
    encoding, mode = attrs.get("weight_encoding"), attrs.get("activation_quantization")
    return mode is not None and (mode == _ROW_TASK_MODES.get(encoding) or (encoding, mode) == ("Q4_0X8", "none"))


_PREFILL_TRANSFORM_OPS = frozenset({
    "tensors.slice", "tensors.slice_to_shape", "tensors.pad", "tensors.concat",
    "tensors.broadcast_to", "math.reduce_sum",
})
_HC_PRE_FAMILIES = {
    "nn.hc_pre_norm": "hc_pre_norm",
    "nn.hc_pre_down_gate": "hc_pre_down_gate",
    "nn.hc_pre_collapse": "hc_pre_collapse",
    "nn.hc8_up_collapse": "hc_pre_collapse",
}
_PREFILL_TASK_OPS = frozenset({
    *_HC_PRE_FAMILIES, "nn.hyper_inject",
    "nn.ple_short_conv", "nn.ple_gated_short_conv", "nn.ple_grouped_gate", "nn.ple_gate",
})
_SYMBOLIC_ROW_TASK_OPS = frozenset({
    "tensors.slice", "tensors.slice_to_shape", "tensors.concat", "tensors.broadcast_to", "nn.staged_routing",
})
_FIXED_ROW_TASK_OPS = (_SYMBOLIC_ROW_TASK_OPS - {"nn.staged_routing"}) | ELEMENTWISE_OP_NAMES | {"tensors.pad"}
_ONE_OWNER = ExecutionMesh.fixed((1,))
_DYNAMIC = ExecutionMesh.dynamic()
_HC_DYNAMIC_OPS = frozenset({"nn.hc_pre_norm", "nn.hc_pre_collapse", "nn.hc8_up_collapse"})


def _ordinary(node, *, dynamic: bool = False, axes=None):
    mesh = _DYNAMIC if dynamic else ExecutionMesh.fixed((1,), axes=axes) if axes else _ONE_OWNER
    node = with_execution_mesh(node, mesh)
    return replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"})
