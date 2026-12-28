# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register builtin encoders and lower bufferized Triton call operands."""


from flagmega.abi.package.call_encoding import call_metadata, encoder_arguments
from flagmega.compiler.codegen.triton.families.bindings.attention.attention import (
    _cache_update_call,
    _ordinary_paged_attention_call,
    _paged_attention_combine_call,
    _paged_attention_partial_call,
    _rotary_embedding_call,
)
from flagmega.compiler.codegen.triton.families.bindings.attention.ragged import (
    ragged_kv_update_call,
    ragged_paged_attention_call,
    rope_call,
    rotary_positions_call,
    sdpa_call,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _FAMILY_ENCODERS,
    _ascend_encoder_arguments,
    _bind_explicit_task_recipe,
    _bind_rendered_operands,
    bind_active_shape,
    register_family_encoder,
    supports_vectorized_q8,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _MAX_OWNER_LOCAL_ROWS as _MAX_OWNER_LOCAL_ROWS,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _access_in_result_domain as _access_in_result_domain,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _bind_transfer_pipeline_parameters as _bind_transfer_pipeline_parameters,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _buffer as _buffer,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _buffers as _buffers,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _call_metadata as _call_metadata,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _call_runtime_arguments as _call_runtime_arguments,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _encoder_arguments as _encoder_arguments,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _next_power_of_two as _next_power_of_two,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _parameter as _parameter,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _pointer as _pointer,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _same_suffix_local_mapping as _same_suffix_local_mapping,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _scalar_expression as _scalar_expression,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _scalar_last_axis_domain as _scalar_last_axis_domain,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _scalar_local_domain as _scalar_local_domain,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _static_shape as _static_shape,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _triton_dtype as _triton_dtype,
)
from flagmega.compiler.codegen.triton.families.bindings.common import (
    _unflattened_coordinates as _unflattened_coordinates,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _boxing_call,
    _exclusive_participation_active,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _canonical_writer_active as _canonical_writer_active,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _compact_source_coordinates as _compact_source_coordinates,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _cross_chip_partial_source as _cross_chip_partial_source,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _distributed_unique_writer_active as _distributed_unique_writer_active,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _linear_owner_expression as _linear_owner_expression,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _mesh_coordinate as _mesh_coordinate,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _partial_group_owner_expression as _partial_group_owner_expression,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _partial_group_owner_expression_for_axes as _partial_group_owner_expression_for_axes,
)
from flagmega.compiler.codegen.triton.families.bindings.distributed.boxing import (
    _physical_component_owner as _physical_component_owner,
)
from flagmega.compiler.codegen.triton.families.bindings.matmul.matmul import _dense_matmul_call
from flagmega.compiler.codegen.triton.families.bindings.matmul.matmul import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.compiler.codegen.triton.families.bindings.recurrent import (
    _gdn_convolution_call,
)
from flagmega.compiler.codegen.triton.families.bindings.recurrent.depthwise_convolution import (
    depthwise_state_convolution_call,
)
from flagmega.compiler.codegen.triton.families.bindings.recurrent.dynamic_conv import dynamic_conv_call
from flagmega.compiler.codegen.triton.families.bindings.recurrent.gated_delta_net import gated_delta_net_call
from flagmega.compiler.codegen.triton.families.bindings.recurrent.ragged import ragged_gdn_convolution_call
from flagmega.compiler.codegen.triton.families.bindings.sampling import _greedy_sample_call
from flagmega.compiler.codegen.triton.families.bindings.tensor import (
    broadcast_to_call,
    concat_call,
    gather_call,
    tensor_transform_call,
    vector_relayout_call,
)
from flagmega.compiler.codegen.triton.families.block_quant_matmul import (
    quantize_nvfp4_call,
    quantize_q8_1_call,
)
from flagmega.compiler.codegen.triton.families.elementwise import (
    _elementwise_call,
)
from flagmega.compiler.codegen.triton.families.embedding import _embedding_call
from flagmega.compiler.codegen.triton.families.fused_blocks import (
    conv2d_call,
    gated_residual_add_call,
    gated_residual_norm_call,
    norm_rope_call,
    swiglu_call,
)
from flagmega.compiler.codegen.triton.families.layout import gather_rows_call
from flagmega.compiler.codegen.triton.families.moe import (
    bank_resolve_call,
    bank_stage_async_call,
    grouped_matmul_call,
    moe_combine_call,
    moe_route_call,
)
from flagmega.compiler.codegen.triton.families.norm import _layer_norm_call, _rms_norm_call, l2_normalization_call
from flagmega.compiler.codegen.triton.families.quantized_matmul import quantized_matmul_call
from flagmega.compiler.codegen.triton.families.reduce import reduce_sum_call, softmax_call, top_k_call
from flagmega.compiler.codegen.triton.families.sparse_attention import (
    paged_sparse_index_select_call,
    sparse_index_select_call,
)
from flagmega.compiler.codegen.triton.families.symbolic_matmul import symbolic_matmul_call
from flagmega.errors import CodegenError

_FAMILY_ENCODERS.update({
    "l2_normalization": l2_normalization_call,
    "concat": concat_call,
    "broadcast_to": broadcast_to_call,
    "softmax": softmax_call,
    "reduce_sum": reduce_sum_call,
    "top_k": top_k_call,
    "repack": vector_relayout_call,
    "pad": tensor_transform_call,
    "permute": tensor_transform_call,
    "slice": tensor_transform_call,
    "gather": gather_call,
    "embedding": _embedding_call,
    "moe_route": moe_route_call,
    "bank_resolve": bank_resolve_call,
    "bank_stage_async": bank_stage_async_call,
    "grouped_matmul": grouped_matmul_call,
    "quantized_matmul": quantized_matmul_call,
    "quantize_nvfp4": quantize_nvfp4_call,
    "quantize_q8_1": quantize_q8_1_call,
    "symbolic_matmul": symbolic_matmul_call,
    "moe_combine": moe_combine_call,
    "sparse_index_select": sparse_index_select_call,
    "paged_sparse_index_select": paged_sparse_index_select_call,
    "rms_norm": _rms_norm_call,
    "layer_norm": _layer_norm_call,
    "gated_residual_add": gated_residual_add_call,
    "gated_residual_norm": gated_residual_norm_call,
    "norm_rope": norm_rope_call,
    "swiglu": swiglu_call,
    "rope": rope_call,
    "distributed_boxing": _boxing_call,
    "rotary_positions": rotary_positions_call,
    "ragged_kv_update": ragged_kv_update_call,
    "ragged_paged_attention": ragged_paged_attention_call,
    "sdpa": sdpa_call,
    "ragged_gdn_convolution": ragged_gdn_convolution_call,
    "gather_rows": gather_rows_call,
    "gdn_convolution": _gdn_convolution_call,
    "gated_delta_net": gated_delta_net_call,
    "depthwise_state_convolution": depthwise_state_convolution_call,
    "dynamic_conv": dynamic_conv_call,
    "elementwise": _elementwise_call,
    "dense_matmul": _dense_matmul_call,
    "conv2d": conv2d_call,
    "rotary_embedding": _rotary_embedding_call,
    "update_paged_attention_kv_cache": _cache_update_call,
    "paged_attention_split": _ordinary_paged_attention_call,
    "paged_attention_partial": _paged_attention_partial_call,
    "paged_attention_combine": _paged_attention_combine_call,
    "greedy_sample": _greedy_sample_call,
})


def prepare_kernel_calls(
    raw_calls,
    *,
    function_name: str,
    readonly_device_views=None,
    owned_pool_origins=None,
    platform=None,
    runtime_dimensions=None,
) -> list[dict[str, object]]:
    """Lower bufferized PrimFunction calls to structured template operands."""

    calls: list[dict[str, object]] = []
    for ordinal, raw in enumerate(raw_calls):
        call = call_metadata(raw, function_name, ordinal)
        family = call["family"]
        encoder = _FAMILY_ENCODERS.get(family)
        if encoder is None:
            raise CodegenError(f"TIR call {call['call']!r} has no renderer for {family}/{call['variant']}.")
        encoder_raw = encoder_arguments(raw, family, owned_pool_origins, readonly_device_views)
        if runtime_dimensions:
            encoder_raw = {
                **encoder_raw,
                "dynamic_active_prefix": True,
                **{
                    group: [
                        {**parameter, "buffers": [
                            {**binding, "abi": bind_active_shape(binding["abi"], runtime_dimensions)}
                            for binding in parameter["buffers"]
                        ]}
                        for parameter in encoder_raw[group]
                    ]
                    for group in ("inputs", "outputs", "workspaces")
                },
            }
            call["arguments"].extend(runtime_dimensions.values())
            call["signature"] = ", ".join(call["arguments"])
        if family in {
            "sparse_experts_gate_up", "sparse_experts_down", "sparse_experts_dispatch", "sparse_experts_weighted_sum",
        } and "task_mapping" in raw["parameters"]:
            encoder_raw = {**encoder_raw, "platform": platform}
        if family == "dsa_paged_attention" and (
            raw["parameters"].get("corex_decode_heads") is True
            or raw["variant"] == "bi_v150_decode_phased"
        ):
            encoder_raw = {**encoder_raw, "platform": platform}
        if platform == "iluvatar" and (
            family in {
                "dense_matmul", "elementwise", "reduce_sum", "gdn_convolution",  "slice",
                  "staged_routing",
            }
            and "task_mapping" in raw["parameters"]
        ):
            encoder_raw = {**encoder_raw, "platform": platform}
        if platform == "ascend":
            encoder_raw = {
                **_ascend_encoder_arguments(encoder_raw),
                "kv_cache_token_row_fastpath": True,
                "kv_cache_round_f32_slots": True,
            }
        elif platform is not None:
            encoder_raw = {**encoder_raw, "platform": platform}
        call.update(encoder(encoder_raw))
        _bind_explicit_task_recipe(call, raw)
        call["participation_active"] = _exclusive_participation_active(raw)
        _bind_rendered_operands(call, raw, family)
        calls.append(call)
    return calls
__all__ = ["prepare_kernel_calls", "register_family_encoder", "supports_vectorized_q8"]
