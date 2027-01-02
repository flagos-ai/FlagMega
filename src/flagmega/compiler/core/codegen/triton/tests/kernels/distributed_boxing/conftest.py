# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Small real-IR producers for distributed Boxing kernel tests."""

from flagmega import ir as fm
from flagmega.compiler import Compiler


def partial_sum_module(values=1, partial_axes=(0, 1), *, use_mean=False):
    placement = fm.Placement((8, 16), "yx", "bb")
    preserved_axes = tuple(axis for axis in range(2) if axis not in partial_axes)
    owners = 1
    for axis in partial_axes:
        owners *= placement.hierarchy[axis]
    value_type = fm.tensor_type("float32", (values, owners))
    outer = (fm.SBP.split_block_cyclic(preserved_axes, 1) if preserved_axes else fm.SBP.broadcast())
    distributed = fm.DistributedType(
        value_type,
        (outer, fm.SBP.split_contiguous(partial_axes, 1)),
        placement,
    )

    class PartialSum(fm.Module):

        def forward(self):
            source = self.input("source", value_type)
            local = fm.F.distributed.force_boxing(source, distributed, name="load")
            square = fm.F.math.mul(local, local, name="square")
            operands = (local, square) if use_mean else (square,)
            reduced = []
            for operand in operands:
                partial = fm.F.math.reduce_sum(operand, axes=(1,), keep_dims=True)
                assert partial.type.partial is not None
                materialized = fm.F.distributed.force_boxing(partial, fm.logical_type(partial.type))
                reduced.append(fm.F.tensors.reshape(materialized, (1, values, 1)))
            result = fm.F.tensors.concat(*reduced, axis=0) if use_mean else reduced[0]
            self.function("main", (source, ), (result, ))

    module = PartialSum(
        dialect="distributed",
        stage="distribute",
        entry="main",
        metadata={"auto_distribution": {"placement": placement.to_data()}},
    ).build()
    return Compiler().compile(module).module, owners
