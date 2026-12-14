# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from flagmega import Compiler, CompileOptions, ir
from flagmega.importer import import_qwen3_model
from tests.qwen3.helpers import full_checkpoint_wmma


def test_fused_qwen_lm_head_cost_skips_absent_scale_and_addend():
    """Cost the real strict projection, including its FP32 result but no phantom input reads."""
    checkpoint = full_checkpoint_wmma(num_hidden_layers=3, hidden=256, intermediate=512, vocab=256)
    imported = import_qwen3_model(checkpoint)
    strict = replace(imported, metadata={**imported.metadata, "floating_point_contract": "strict"})
    compiler = Compiler(CompileOptions(target="metax-c550"))
    frozen = compiler.compile(strict, stop_after="pre-distribution-freeze").module
    head = frozen.node_map["lm_head.vectorized.compute"]
    inputs = tuple(frozen.node_map[name] for name in head.inputs)
    assert head.op == "ftt.packed_matmul" and head.attrs["post_ops"]
    assert all(isinstance(node.type, ir.NoneType) for node in inputs[2:]) and len(inputs) == 4

    cost = ir.get_definition(head.op).cost_factors(inputs, head.attrs, head.type)
    assert cost.block_local_memory_load_bytes == (256 + 256 * 256) * 2
    assert cost.block_local_memory_store_bytes == 256 * 4
    assert cost.simt_fma_operations == 256 * 256

    # A present addend must match the *unfused* packed output type. Its bytes
    # are charged even though the fused body itself stays in registers.
    from flagmega.ir.op_fusion import semantic_inputs, split_ops
    from flagmega.ir.ops.core import tensor_nbytes

    definition = ir.get_definition(head.op)
    addend_type = definition.infer_call_type(semantic_inputs(definition, inputs, head.attrs), split_ops(head.attrs))
    addend = replace(inputs[-1], op='builtin.var', type=addend_type)
    with_addend = definition.cost_factors((*inputs[:3], addend), head.attrs, head.type)
    addend_bytes = tensor_nbytes(addend_type)
    assert addend_bytes and with_addend.block_local_memory_load_bytes == cost.block_local_memory_load_bytes + addend_bytes
    assert with_addend.block_local_memory_store_bytes == cost.block_local_memory_store_bytes
    assert with_addend.simt_fma_operations == cost.simt_fma_operations

    # The search also prices the distributed types, not just the logical operands above.
    assert compiler.compile(frozen, stop_after="propose-distribution").module.stage == "distribution_candidates"
