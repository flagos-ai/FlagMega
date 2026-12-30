# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatible dense final-axis packets share one reusable input ABI."""

import pytest
from flagmega import ir as fm


def test_repeated_logical_views_use_one_physical_result_binding():
    from flagmega.compiler import Compiler

    class Repeated(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (16, )), id="value")
            result = fm.F.math.add(value, value)
            self.function("main", (value, ), (result, result))

    compiled = Compiler().compile(Repeated(dialect="high_level", stage="imported", entry="main").build()).module
    worker = compiled.execution_function_map["main"]
    logical = tuple(buffer for _, buffers in fm.verify_buffer_plan(compiled).function_map["main"].outputs
                    for buffer in buffers)
    assert len(set(logical)) < len(logical)
    assert worker.results == tuple(dict.fromkeys(logical))


def test_conflicting_physical_result_bindings_are_rejected():
    from types import SimpleNamespace

    from flagmega.errors import IRVerificationError
    from flagmega.compiler.core.passes.tir.lowering.materialize_execution_functions import _nested_call

    record = SimpleNamespace(arguments=(), results=(("result", "first"), ("result", "second")))
    with pytest.raises(IRVerificationError, match="binds physical result.*different caller buffers"):
        _nested_call("main", SimpleNamespace(id="call"), record, None, ())
