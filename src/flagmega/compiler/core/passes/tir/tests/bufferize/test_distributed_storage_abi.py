# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.passes.distributed.tests.helpers import matmul_module


def test_buffer_plan_promotes_producer_abi_for_program_output_sharded_view():
    module = Compiler().compile(matmul_module()).module
    plan = fm.verify_buffer_plan(module)

    weight = plan.buffer_map["weight.reshard2"]
    local_output = plan.buffer_map["output"]
    gathered_output = plan.buffer_map[module.function_map["main"].outputs[0]]
    assert weight.distributed_storage_kind is fm.DistributedBufferStorageKind.CANONICAL_GLOBAL
    assert local_output.distributed_storage_kind is fm.DistributedBufferStorageKind.CANONICAL_GLOBAL
    assert local_output.local_shape == (1, 8)
    assert local_output.nbytes == 2048
    assert local_output.mem_span.buffer.nbytes == 2048
    assert local_output.strides == (1024, 1)
    assert gathered_output.distributed_storage_kind is fm.DistributedBufferStorageKind.CANONICAL_GLOBAL
    assert local_output.mem_span.must_alias(gathered_output.mem_span)

    matmul = next(function for function in module.kernel_definitions
                  if fm.kernel_dispatch_of(function).semantic_op == "math.matmul")
    result = matmul.output_parameters[0].buffers[0]
    assert result.distributed_type == local_output.distributed_type
    assert result.distributed_storage_kind is fm.DistributedBufferStorageKind.CANONICAL_GLOBAL
    assert result.mem_span.size.fixed_value == 2048
    assert result.mem_span.buffer.size.fixed_value == 2048
