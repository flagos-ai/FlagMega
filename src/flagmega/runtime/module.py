# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for generated Triton runtimes."""

from flagmega.runtime.backends.elementwise_runtime import (
    GeneratedAddModule as GeneratedAddModule,
    GeneratedElementwiseModule as GeneratedElementwiseModule,
)
from flagmega.runtime.entry_adapters import (
    GeneratedTirCompositeModelModule as GeneratedTirCompositeModelModule,
    GeneratedTirGatedDeltaNetModule as GeneratedTirGatedDeltaNetModule,
    GeneratedTirPagedAttentionLayerModule as GeneratedTirPagedAttentionLayerModule,
    GeneratedTirPagedAttentionModelModule as GeneratedTirPagedAttentionModelModule,
    GeneratedTirSingleTensorModule as GeneratedTirSingleTensorModule,
    _is_host_staged_decode_entry as _is_host_staged_decode_entry,
    entry_interface as entry_interface,
    tir_runtime_type as tir_runtime_type,
)
from flagmega.runtime.states.recurrent import (
    GatedDeltaNetState as GatedDeltaNetState,
)
from flagmega.runtime.states.composite import (
    CompositeModelState as CompositeModelState,
    _dsa_state_config_from_entry as _dsa_state_config_from_entry,
    _dsa_state_values as _dsa_state_values,
    _materialized_state_type as _materialized_state_type,
    _paged_state_values as _paged_state_values,
)
from flagmega.runtime.states.entry_configs import (
    _gdn_state_config_from_entry as _gdn_state_config_from_entry,
    _paged_state_config_from_entry as _paged_state_config_from_entry,
)
from flagmega.runtime.tensor_abi import (
    _allocate_tensor as _allocate_tensor,
    _bind_ref_buffers as _bind_ref_buffers,
    _device_core_count as _device_core_count,
    _fixed_shape as _fixed_shape,
    _named_tensor_outputs as _named_tensor_outputs,
    _output_by_dtype as _output_by_dtype,
    _resolve_runtime_device as _resolve_runtime_device,
    _runtime_chip_index as _runtime_chip_index,
    _runtime_tensor_shape as _runtime_tensor_shape,
    _single_tensor_output as _single_tensor_output,
    _torch as _torch,
    _torch_dtype as _torch_dtype,
    _typed_byte_view as _typed_byte_view,
    _validate_artifact_device as _validate_artifact_device,
    _validate_ir_tensor as _validate_ir_tensor,
)
from flagmega.runtime.call_graph_runtime import (
    BaseCallGraphRuntime as BaseCallGraphRuntime,
    _CapturedCallGraph as _CapturedCallGraph,
    _ExpertBankCapture as _ExpertBankCapture,
)
from flagmega.runtime.prepared import (
    PreparedKernel as PreparedKernel,
    ResourceContract as ResourceContract,
    prepare_jit_kernel as prepare_jit_kernel,
)
from flagmega.runtime.backends.triton_runtime import (
    _resource_contract as _resource_contract,
    _requires_grid_wide_sync as _requires_grid_wide_sync,
    _target_shared_memory_capacity_bytes as _target_shared_memory_capacity_bytes,
    _triton_readonly_device_pool as _triton_readonly_device_pool,
    TritonCallGraphRuntime as _TritonCallGraphRuntime,
    create_triton_tir_runtime as _compat_create_triton_tir_runtime,
)

GeneratedTirCallGraphModule = _TritonCallGraphRuntime
create_tir_runtime = _compat_create_triton_tir_runtime
from flagmega.ir import verify_buffer_plan as verify_buffer_plan
