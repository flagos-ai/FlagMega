# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.compiler.targets import (
    FttTargetOptions,
    NvidiaSm90Target,
    PyFttTargetOptions,
)


def _options() -> FttTargetOptions:
    return FttTargetOptions(
        placements=(fm.Placement((2, 4), "xy", "db"), ),
        vector_lane_bytes=32,
        vector_max_axes=1,
        packing_vector_bytes=32,
        packing_k_pack=4,
    )


def _add_module() -> fm.IRModule:

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value_type = fm.tensor_type("bfloat16", (1, 16))
            lhs = self.input("lhs", value_type, id="lhs")
            rhs = self.input("rhs", value_type, id="rhs")
            output = fm.F.math.add(lhs, rhs, name="output")
            self.function("main", (lhs, rhs), (output, ))

    return Graph().build()


def test_ftt_options_round_trip_and_configure_backend_rules():
    options = _options()
    loaded = FttTargetOptions.from_data(options.to_data())
    target = NvidiaSm90Target(options=loaded)

    assert loaded == options
    assert target.distributed_placements(_add_module()) == options.placements
    assert target.vectorization_policy.lane_bytes == 32
    assert target.vectorization_policy.max_axes == 1
    assert target.packing_policy.vector_bytes == 32
    assert target.packing_policy.k_pack == 4
    assert target.distribution_policy.identity.startswith("ftt-auto-distributed/v11(")
    assert "block_bytes=128" in target.distribution_policy.identity


def test_pyftt_split_policy_is_editable_and_round_trips_with_target_options():
    options = PyFttTargetOptions.from_ftt_options(_options(), block_cyclic_block_bytes=256)

    loaded = FttTargetOptions.from_data(options.to_data())
    target = NvidiaSm90Target(options=loaded)

    assert loaded == options
    assert isinstance(loaded, PyFttTargetOptions)
    assert target.options.block_cyclic_block_bytes == 256
    assert "block_bytes=256" in target.distribution_policy.identity


def test_ftt_options_reject_invalid_rule_parameters():
    with pytest.raises(IRSchemaError, match="vector_lane_bytes"):
        replace(_options(), vector_lane_bytes=0)
    with pytest.raises(IRSchemaError, match="at least one placement"):
        replace(_options(), placements=())
    with pytest.raises(IRSchemaError, match="positive power of two"):
        PyFttTargetOptions.from_ftt_options(_options(), block_cyclic_block_bytes=96)


def test_selected_tir_records_options_and_rejects_different_active_options():
    selected = Compiler().compile(_add_module(), stop_after="lower-tir").module
    snapshot = FttTargetOptions.from_data(selected.metadata["target_options"])

    assert snapshot == NvidiaSm90Target().options
    with pytest.raises(IRVerificationError, match="target-options snapshot differs"):
        NvidiaSm90Target(options=_options()).verify_ir(selected)
