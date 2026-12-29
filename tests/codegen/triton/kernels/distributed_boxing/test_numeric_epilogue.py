# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure ownership copies own conversion without crossing a reduction."""

from tests.compiler_host import compiler_for_target

from dataclasses import replace
import pytest
from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.layout.fusion import fusion_rules
from flagmega.compiler.core.passes.core.rewriter import DataflowPass
from flagmega.compiler.core.rewrite.engine.utility import make_node
from tests.devices import is_nvidia_sm90


def graph(
    mode="direct",
    *,
    shared=False,
    exported=False,
    partial=False,
    exclusive=False,
    identity=False,
    levels="bb",
    remote=False,
):
    mesh = fm.Placement(
        (2, 4) if levels == "cb" else (4, 2) if levels == "bc" else (4, 4),
        "cy" if levels == "cb" else "yc" if levels == "bc" else "yx",
        levels,
    )
    b = fm.SBP.broadcast()
    tensor = fm.tensor_type(fm.vector_type("float32" if mode == "roundtrip" else "bfloat16", (8, )), (1, 32))
    owner_axis = levels.index("c") if remote else 1
    x_type = fm.DistributedType(
        tensor,
        (b, b) if exclusive else (b, fm.SBP.split_contiguous((owner_axis, ), 32 // mesh.hierarchy[owner_axis])),
        mesh,
        partial=fm.SBP.partial((0, )) if partial else None,
        exclusive=fm.SBP.exclusive((0, )) if exclusive else None,
    )
    if identity:
        x_type = fm.DistributedType(tensor, (b, b), mesh)
    x = fm.Node("x", "builtin.var", (), x_type, attrs={"name": "x"})
    destination = fm.DistributedType(tensor, (b, b), mesh)
    nodes = [x]
    producer = x
    if remote:
        producer = make_node("math.add", "owned", (x, x), {}, {})
        nodes.append(producer)
    copy = make_node("distributed.force_boxing", "copy", (producer, ), {"new_type": destination}, {})
    nodes.append(copy)
    value = copy
    if mode == "roundtrip":
        value = make_node("tensors.cast", "narrow", (value, ), {"dtype": fm.vector_type("bfloat16", (8, ))}, {})
        nodes.append(value)
    if mode == "scalar_view":
        value = make_node("tensors.bitcast", "scalar_view", (value, ), {"dtype": "bfloat16"}, {})
        nodes.append(value)
    elif mode == "owner_view":
        axis = levels.index("b") if remote else 1
        view_type = replace(destination, axis_policies=(b, fm.SBP.split_contiguous((axis, ),
                                                                                   32 // mesh.hierarchy[axis])))
        value = make_node("distributed.sharded_view", "owner_view", (value, ), {"new_type": view_type}, {})
        nodes.append(value)
    dtype = "float32" if mode == "scalar_view" else fm.vector_type("float32", (8, ))
    result = make_node("tensors.cast", "result", (value, ), {"dtype": dtype}, {})
    nodes.append(result)
    outputs = [result.id]
    if exported:
        outputs.append(copy.id)
    if shared:
        other = make_node("math.add", "other", (copy, copy), {}, {})
        nodes.append(other)
        outputs.append(other.id)
    return fm.verify_module(
        fm.IRModule(
            "distributed",
            "distribute",
            tuple(nodes),
            (fm.Function("main", ("x", ), tuple(outputs)), ),
            "main",
            metadata={"auto_distribution": {"placement": mesh.to_data()}},
        ))


@pytest.mark.parametrize("reason", ["shared", "exported", "partial", "exclusive", "identity"])
def test_numeric_copy_does_not_cross_an_unproven_boundary(reason):
    source = graph(**{reason: True})
    result = fm.verify_module(DataflowPass("Fuse", fusion_rules()).run(source))
    assert result.node_map["result"].op == "tensors.cast"
    assert not result.node_map["copy"].attrs.get("post_ops")


def test_scalar_bit_reinterpretation_is_not_numeric_lane_regrouping():
    source = graph("direct")
    copy = source.node_map["copy"]
    bits = make_node("tensors.bitcast", "bits", (copy, ), {"dtype": fm.vector_type("float16", (8, ))}, {})
    wide = make_node("tensors.cast", "result", (bits, ), {"dtype": fm.vector_type("float32", (8, ))}, {})
    source = fm.verify_module(replace(source, nodes=(*source.nodes[:-1], bits, wide)))
    result = fm.verify_module(DataflowPass("Fuse", fusion_rules()).run(source))
    assert result.node_map["result"].op == "tensors.cast"


def test_shared_lane_view_preserves_the_unconverted_public_value():
    source = graph("scalar_view")
    fn = source.functions[0]
    source = fm.verify_module(replace(source, functions=(replace(fn, outputs=(*fn.outputs, "scalar_view")), )))
    result = fm.verify_module(DataflowPass("Fuse", fusion_rules()).run(source))
    assert result.node_map["result"].op == "tensors.cast"
