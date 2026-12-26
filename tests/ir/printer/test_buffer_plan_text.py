# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from flagmega.compiler import Compiler
from flagmega import ir as fm
from flagmega.ir.serde.printer import script_source


def _make_projection_module():
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    activation = fm.tensor_type("bfloat16", [1, 128])
    weight = fm.tensor_type("bfloat16", [128, 128])
    source = builder.var("source", activation, id="source")
    rhs = builder.weight("rhs", weight, source="weights", key="rhs", id="rhs")
    result = builder.call(
        "math.matmul",
        [source, rhs],
        activation,
        id="result",
        attrs={"transpose_a": False, "transpose_b": True},
    )
    builder.function("main", [source], [result])
    return builder.build(entry="main")


def test_bufferized_script_prints_physical_buffers_memspans_and_aliases():
    module = Compiler().compile(_make_projection_module(), stop_after="bufferize").module

    source = script_source(module)

    assert "// physical buffers" in source
    assert "T.PhysicalBuffer(" in source
    assert "// logical buffer views" in source
    assert "MemSpan: T.MemSpan(" in source
    assert "T.Buffer(Dist(" in source
    assert "DistributedStorage: canonical_global" in source
    assert "PhysicalId" not in source
    assert "ByteOffset" not in source
    views = source.split("// logical buffer views\n", 1)[1]
    buffer_lines = [line for line in views.splitlines() if line.startswith("T.Buffer(")]
    assert buffer_lines
    assert all(") // %" in line for line in buffer_lines)
    assert " = T.Buffer(" not in views
