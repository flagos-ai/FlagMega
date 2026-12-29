# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.core.passes.core.macro_graph import finish_boundary_layouts
from flagmega.compiler.core.passes.core.pipeline import TargetHooks
from flagmega.compiler.core.passes.distributed.pass_driver import AutoDistributedPass
from flagmega.compiler.targets import NvidiaSm90Target

from .helpers import qwen3_packed_module


@pytest.fixture(scope="module")
def distributed_module():
    target = NvidiaSm90Target()
    return AutoDistributedPass.run(_run_post_packing(qwen3_packed_module(), target), target)


def _run_post_packing(module, target):
    return finish_boundary_layouts(module, target, TargetHooks(target))


def test_qwen3_h800_uses_reference_two_dimensional_block_mesh(distributed_module):
    result = distributed_module
    placement = fm.Placement((8, 16), "yx", "bb")
    distributed = [leaf for node in result.nodes for leaf in _distributed_tensor_leaves(node.type)]
    assert distributed
    assert all(leaf.placement == placement for leaf in distributed)
    gate_up = result.node_map["mlp_gate_up"].type
    assert isinstance(gate_up, fm.DistributedType)
    assert gate_up.axis_policies[-1].hierarchy_axes == (0, 1)
    down_node = result.node_map["mlp_down"]
    down = down_node.type
    assert isinstance(down, fm.DistributedType)
    # Joint epilogue/publication costs can favor output-N owners over an
    # all-K split. Check the distribution contract, not one optimizer pick.
    split_axes = {
        axis
        for policy in down.axis_policies if isinstance(policy, fm.SBPSplit) for axis in policy.hierarchy_axes
    }
    partial_axes = set(down.partial.axes) if down.partial is not None else set()
    assert split_axes.isdisjoint(partial_axes)
    assert split_axes | partial_axes == {0, 1}
    assert fm.get_definition(down_node.op).infer_type(tuple(result.node_map[value] for value in down_node.inputs),
                                                      down_node.attrs) == down


def test_post_attention_norm_replication_avoids_internal_widening_view():

    class Norm(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, 128)))
            weight = self.input("weight", fm.tensor_type("bfloat16", (128, )))
            result = fm.F.nn.rms_norm(value, weight, epsilon=1e-6, name="post_attention_norm")
            self.function("main", (value, weight), (result, ))

    module = Norm(dialect="high_level", stage="imported", entry="main").build()
    compiler = Compiler(CompileOptions(placement=fm.Placement((2, 2), "yx", "bb")))
    proposed = compiler.compile(module, stop_after="distribute").module
    result = AutoDistributedPass.apply(proposed, compiler.target)
    normalized = result.node_map["post_attention_norm"]
    assert isinstance(normalized.type, fm.DistributedType)
    assert all(isinstance(policy, fm.SBPBroadCast) for policy in normalized.type.axis_policies)
    assert not any(node.op == "distributed.sharded_view" and node.inputs == ("post_attention_norm", )
                   for node in result.nodes)


def test_qwen3_every_compute_tensor_leaf_is_distributed_after_auto_dist(distributed_module):
    result = distributed_module

    for node in result.nodes:
        if not node.inputs:
            # Function parameters and checkpoint storage are originators.  As
            # in reference, an explicit ShardedView introduces their dist type.
            continue
        assert not _logical_tensor_leaves(
            node.type), (f"{node.id} ({node.op}) retained logical tensor result {node.type!r}")
        if node.op.startswith("distributed."):
            continue
        definition = fm.get_definition(node.op)
        for input_id, parameter in zip(node.inputs, definition.input_parameters):
            # Match the reference VisitLeafArgument behavior: Attribute operands
            # remain editable graph values but have no SBP/distributed type.
            if parameter.parameter_kind != fm.ParameterKind.INPUT:
                continue
            input_type = result.node_map[input_id].type
            assert not _logical_tensor_leaves(input_type), (f"{node.id} ({node.op}) consumes logical tensor input "
                                                            f"{input_id}: {input_type!r}")


def test_qwen3_attention_and_program_output_keep_distributed_types(tmp_path, distributed_module):
    result = distributed_module
    for role in ("query", "key", "value"):
        packed = result.node_map[f"self_attention_{role}_cache_pack"]
        assert isinstance(packed.type, fm.DistributedType)
        assert isinstance(packed.type.tensor.dtype, fm.VectorType)
    key_update = result.node_map["self_attention_key_cache_update"]
    value_update = result.node_map["updated_state"]
    assert key_update.attrs["cache_kind"] == "key"
    assert value_update.attrs["cache_kind"] == "value"
    assert value_update.inputs[1] == key_update.id
    attention = result.node_map["self_attention_paged_attention"]
    assert value_update.id in attention.inputs
    assert isinstance(attention.type, fm.DistributedType)
    assert isinstance(result.node_map["attention_output"].type, fm.DistributedType)

    output_id, state_id = result.function_map["main"].outputs
    output_type = result.node_map[output_id].type
    assert isinstance(output_type, fm.DistributedType)
    assert all(isinstance(policy, fm.SBPBroadCast) for policy in output_type.axis_policies)
    assert isinstance(result.node_map[state_id].type, fm.RefType)

    checkpoint = fm.emit_module(result, tmp_path / "auto_distributed.py")
    assert fm.load_module(checkpoint) == result


def test_qwen3_decomposed_attention_preserves_qkv_output_sharding(distributed_module):
    result = distributed_module

    types = [result.node_map[f"self_attention_{role}_flat"].type for role in ("query", "key", "value")]
    for value_type, width in zip(types, (16, 8, 8), strict=True):
        assert isinstance(value_type, fm.DistributedType)
        assert value_type.partial is None
        assert value_type.axis_policies == (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1), width))
    for role in ("query", "key"):
        rotary = result.node_map[f"self_attention_{role}_rope"]
        assert isinstance(rotary.type, fm.DistributedType)
        assert rotary.type.partial is None


def test_qwen3_originators_keep_logical_storage_with_distributed_views(distributed_module):
    result = distributed_module

    assert isinstance(result.node_map["input_ids"].type, fm.TensorType)
    assert isinstance(result.node_map["w_embed_tokens_weight"].type, fm.TensorType)
    for source in ("input_ids", "w_embed_tokens_weight"):
        views = [node for node in result.nodes if node.op == "distributed.sharded_view" and node.inputs == (source, )]
        assert views
        assert all(
            isinstance(node.type, fm.DistributedType) and node.type.tensor == result.node_map[source].type
            for node in views)


def _logical_tensor_leaves(value: fm.IRType) -> tuple[fm.TensorType, ...]:
    if isinstance(value, fm.DistributedType):
        return ()
    if isinstance(value, fm.TensorType):
        return (value, )
    if isinstance(value, fm.TupleType):
        return tuple(leaf for field in value.fields for leaf in _logical_tensor_leaves(field))
    # Reference fields describe mutable state storage, not distributed value
    # leaves in the expression graph.
    return ()


def _distributed_tensor_leaves(value: fm.IRType) -> tuple[fm.DistributedType, ...]:
    if isinstance(value, fm.DistributedType):
        return (value, )
    if isinstance(value, fm.TupleType):
        return tuple(leaf for field in value.fields for leaf in _distributed_tensor_leaves(field))
    return ()
