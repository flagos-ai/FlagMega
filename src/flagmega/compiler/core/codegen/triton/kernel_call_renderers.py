# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable import surface for bufferized Triton call renderers."""

from flagmega.compiler.core.codegen.triton.programs import call_render_registry as _registry

CodegenError = _registry.CodegenError
_FAMILY_ENCODERS = _registry._FAMILY_ENCODERS
_MAX_OWNER_LOCAL_ROWS = _registry._MAX_OWNER_LOCAL_ROWS
_access_in_result_domain = _registry._access_in_result_domain
_ascend_encoder_arguments = _registry._ascend_encoder_arguments
_bind_explicit_task_recipe = _registry._bind_explicit_task_recipe
_bind_rendered_operands = _registry._bind_rendered_operands
_bind_transfer_pipeline_parameters = _registry._bind_transfer_pipeline_parameters
_boxing_call = _registry._boxing_call
_buffer = _registry._buffer
_buffers = _registry._buffers
_cache_update_call = _registry._cache_update_call
_call_metadata = _registry._call_metadata
_call_runtime_arguments = _registry._call_runtime_arguments
_canonical_writer_active = _registry._canonical_writer_active
_compact_source_coordinates = _registry._compact_source_coordinates
_cross_chip_partial_source = _registry._cross_chip_partial_source
_dense_matmul_call = _registry._dense_matmul_call
_distributed_unique_writer_active = _registry._distributed_unique_writer_active
_elementwise_call = _registry._elementwise_call
_embedding_call = _registry._embedding_call
_encoder_arguments = _registry._encoder_arguments
_exclusive_participation_active = _registry._exclusive_participation_active
_gdn_convolution_call = _registry._gdn_convolution_call
_greedy_sample_call = _registry._greedy_sample_call
_k_major_n8_k16_k_contiguity = _registry._k_major_n8_k16_k_contiguity
_linear_owner_expression = _registry._linear_owner_expression
_mesh_coordinate = _registry._mesh_coordinate
_next_power_of_two = _registry._next_power_of_two
_ordinary_paged_attention_call = _registry._ordinary_paged_attention_call
_paged_attention_combine_call = _registry._paged_attention_combine_call
_paged_attention_partial_call = _registry._paged_attention_partial_call
_parameter = _registry._parameter
_partial_group_owner_expression = _registry._partial_group_owner_expression
_partial_group_owner_expression_for_axes = _registry._partial_group_owner_expression_for_axes
_physical_component_owner = _registry._physical_component_owner
_pointer = _registry._pointer
_rms_norm_call = _registry._rms_norm_call
_rotary_embedding_call = _registry._rotary_embedding_call
_same_suffix_local_mapping = _registry._same_suffix_local_mapping
_scalar_expression = _registry._scalar_expression
_scalar_last_axis_domain = _registry._scalar_last_axis_domain
_scalar_local_domain = _registry._scalar_local_domain
_static_shape = _registry._static_shape
_triton_dtype = _registry._triton_dtype
_unflattened_coordinates = _registry._unflattened_coordinates
broadcast_to_call = _registry.broadcast_to_call
call_metadata = _registry.call_metadata
concat_call = _registry.concat_call
encoder_arguments = _registry.encoder_arguments
gather_call = _registry.gather_call
l2_normalization_call = _registry.l2_normalization_call
prepare_kernel_calls = _registry.prepare_kernel_calls
reduce_sum_call = _registry.reduce_sum_call
register_family_encoder = _registry.register_family_encoder
softmax_call = _registry.softmax_call
supports_vectorized_q8 = _registry.supports_vectorized_q8
tensor_transform_call = _registry.tensor_transform_call
top_k_call = _registry.top_k_call
vector_relayout_call = _registry.vector_relayout_call

__all__ = ['prepare_kernel_calls', 'register_family_encoder', 'supports_vectorized_q8']
