# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.tests.test_reshape_view_lowering import ViewLoweringTarget
from flagmega.compiler import Compiler


def _unpack_module(*, axis):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    packed_type = fm.tensor_type(fm.vector_type("bfloat16", (8, )), (2, 4))
    value = builder.var("value", packed_type, id="value")
    unpacked_type = fm.tensor_type("bfloat16", (2, 32)) if axis == 1 else (fm.tensor_type("bfloat16", (16, 4)))
    unpacked = builder.call(
        "tensors.repack",
        (value, ),
        unpacked_type,
        id="unpacked",
        attrs={"dtype": "bfloat16"} if axis == 1 else {"axes": (axis,)},
    )
    builder.function("main", (value, ), (unpacked, ))
    return builder.build(entry="main")


def _bitcast_module():

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(
                dialect="high_level",
                stage="imported",
                entry="main",
            )

        def forward(self):
            packed_type = fm.tensor_type(fm.vector_type("bfloat16", (8, )), (2, 4))
            value = self.input("value", packed_type, id="value")
            result = fm.F.tensors.bitcast(value, fm.DType.BFLOAT16, name="result")
            self.function("main", (value, ), (result, ))

    return Graph().build()


def test_last_axis_unpack_lowers_to_explicit_zero_copy_tir_view():
    target = ViewLoweringTarget()
    lowered = target.tir_lowering_policy.lower(_unpack_module(axis=1), target)

    view = lowered.node_map["unpacked"]
    assert view.op == "tir.buffer_view"
    assert view.attrs == {"alias_kind": "vector_reinterpret"}
    assert view.metadata["lowered_from"] == "tensors.repack"


def test_unpack_requiring_lane_permutation_is_not_silently_made_a_view():
    lowered = Compiler().compile(_unpack_module(axis=0), stop_after="lower-tir").module
    assert lowered.node_map["unpacked"].op == "tir.call"


def test_storage_bitcast_lowers_to_typed_alias_without_a_kernel_candidate():
    target = ViewLoweringTarget()
    lowered = target.tir_lowering_policy.lower(_bitcast_module(), target)

    view = lowered.node_map["result"]
    assert view.op == "tir.buffer_view"
    assert view.attrs == {"alias_kind": "vector_reinterpret"}
    assert view.metadata["lowered_from"] == "tensors.bitcast"
