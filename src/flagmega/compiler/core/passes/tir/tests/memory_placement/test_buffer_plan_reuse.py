# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.errors import IRVerificationError
from flagmega.compiler.core.passes.tir import MEMORY_SPACE_METADATA, materialize_kernel_definitions
from flagmega.compiler.core.passes.tir.lowering.plan_function_memory import plan_function_memory


from flagmega.compiler.core.passes.tir.tests.memory_placement.test_plan_function_memory import _chain, _distributed_type, _kernel_attrs, _options


def test_agent_placement_on_an_alias_cannot_silently_relocate_storage():
    module = _chain(through_view=True)
    view = module.node_map["view"]
    edited = replace(
        module,
        nodes=tuple(
            replace(
                node,
                metadata={**node.metadata, MEMORY_SPACE_METADATA: "block_local_data"},
            ) if node.id == view.id else node for node in module.nodes),
    )

    with pytest.raises(IRVerificationError, match="Alias .* requests memory space"):
        fm.make_buffer_plan(edited, options=_options())


def test_resume_rejects_a_buffer_plan_that_ignores_edited_placement():
    options = _options()
    placed = plan_function_memory(_chain(), options)
    plan = fm.make_buffer_plan(placed, options=options)
    edited = replace(
        placed,
        stage="bufferized_tir",
        dialect="bufferized_tir",
        nodes=tuple(
            replace(
                node,
                metadata={**node.metadata, MEMORY_SPACE_METADATA: "workspace"},
            ) if node.id == "producer" else node for node in placed.nodes),
        metadata={**placed.metadata, "buffer_plan": plan.to_data()},
    )

    with pytest.raises(
            IRVerificationError,
            match="requests memory space 'workspace'.*placed in 'block_local_data'",
    ):
        fm.verify_buffer_plan(edited)


def test_explicit_auto_placement_overrides_optional_inplace_reuse():
    value_type = _distributed_type()
    builder = fm.IRBuilder(dialect="semantic_tir", stage="packaged_tir")
    lhs = builder.var("lhs", value_type, id="lhs")
    rhs = builder.var("rhs", value_type, id="rhs")
    added = builder.call(
        "tir.kernel",
        (lhs, rhs),
        value_type,
        id="added",
        attrs={
            **_kernel_attrs(),
            "semantic_op": "math.add",
        },
    )
    result = builder.call(
        "tir.kernel",
        (added, ),
        value_type,
        id="result",
        attrs=_kernel_attrs(),
    )
    builder.function("main", (lhs, rhs), (result, ))
    module = materialize_kernel_definitions(builder.build(entry="main"))

    placed = plan_function_memory(module, _options())

    assert placed.node_map["added"].metadata[MEMORY_SPACE_METADATA] == ("block_local_data")
    plan = fm.make_buffer_plan(placed, options=_options())
    added_buffer = plan.buffer_map["added"]
    assert added_buffer.storage == "block_local_data"
    assert added_buffer.alias is None


def test_same_pool_inplace_candidate_still_reuses_dead_temporary():
    value_type = _distributed_type()
    builder = fm.IRBuilder(dialect="semantic_tir", stage="packaged_tir")
    source = builder.var("source", value_type, id="source")
    rhs = builder.var("rhs", value_type, id="rhs")
    temporary = builder.call("tir.kernel", (source, ), value_type, id="temporary", attrs=_kernel_attrs())
    added = builder.call(
        "tir.kernel",
        (temporary, rhs),
        value_type,
        id="added",
        attrs={**_kernel_attrs(), "semantic_op": "math.add"},
    )
    result = builder.call("tir.kernel", (added, ), value_type, id="result", attrs=_kernel_attrs())
    builder.function("decode", (source, rhs), (result, ))
    module = materialize_kernel_definitions(builder.build(entry="decode"))

    plan = fm.make_buffer_plan(module, options=_options())

    assert plan.buffer_map["added"].mem_span.must_alias(plan.buffer_map["temporary"].mem_span)


def _exclusive_edge(*, consumer_exclusive):
    placement = fm.Placement((2, 4), "yx", "bb")
    base = fm.DistributedType(fm.tensor_type("float32", (8, 16)), (fm.SBP.broadcast(), fm.SBP.broadcast()), placement)
    exclusive = replace(base, exclusive=fm.SBP.exclusive((0, 1)))
    builder = fm.IRBuilder(dialect="semantic_tir", stage="packaged_tir")
    source = builder.var("source", exclusive, id="source")
    producer = builder.call("tir.kernel", (source, ), exclusive, id="producer", attrs=_kernel_attrs())
    # A bitcast preserves the producer's owner identity while its consumer
    # publishes a value for every block, as an E slice feeding split matmul does.
    view = builder.call("tir.buffer_view", (producer, ), exclusive, id="view",
                        attrs={"alias_kind": "vector_reinterpret"})
    consumer_type = exclusive if consumer_exclusive else base
    consumer = builder.call("tir.kernel", (view, ), consumer_type, id="consumer", attrs=_kernel_attrs())
    builder.function("main", (source, ), (consumer, ))
    return materialize_kernel_definitions(builder.build(entry="main"))


def test_exclusive_value_shared_by_other_block_consumers_keeps_global_backing():
    placed = plan_function_memory(_exclusive_edge(consumer_exclusive=False), _options())
    assert MEMORY_SPACE_METADATA not in placed.node_map["producer"].metadata


def test_exclusive_value_with_same_owner_consumers_keeps_private_backing():
    placed = plan_function_memory(_exclusive_edge(consumer_exclusive=True), _options())
    assert placed.node_map["producer"].metadata[MEMORY_SPACE_METADATA] == "block_local_data"
