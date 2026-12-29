# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.compiler.core.codegen.cpp.expressions import translate
from flagmega.compiler.core.codegen.cpp.platforms.hexagon.chunks import plan_finished_chunks
from flagmega.compiler.core.codegen.cpp.renderer import attach_hexagon_rdata_chunks
from flagmega.errors import CodegenError


def test_chunks_are_reported_behind_their_last_reader():
    chunks = [(0, 0), (0, 512), (512, 1024)]
    used_0: set[int] = set()
    expr_0 = translate("rdata.to(tl.pointer_type(tl.float32)) + 16", rdata_chunks=chunks, used_chunks=used_0)
    assert expr_0 == "reinterpret_cast<float *>(ftt_rdata_chunk[0] + 64LL)"
    assert used_0 == {0}

    used_1: set[int] = set()
    expr_1 = translate("rdata.to(tl.pointer_type(tl.uint8)) + 512", rdata_chunks=chunks, used_chunks=used_1)
    assert expr_1 == "reinterpret_cast<unsigned char *>(ftt_rdata_chunk[1] + 0LL)"
    assert used_1 == {1}

    with pytest.raises(CodegenError, match="non-constant offset"):
        translate("rdata.to(tl.pointer_type(tl.float32)) + i", rdata_chunks=chunks)

    assert plan_finished_chunks([{0}, {0, 1}, {1}]) == {1: [0]}
    descriptor = {
        "platform": "hexagon",
        "entry_events": [
            {"kind": "function_call", "callee": "layer", "arguments": "rdata.to(tl.pointer_type(tl.uint8)) + 0"},
            {
                "kind": "function_call",
                "callee": "layer",
                "arguments": "rdata.to(tl.pointer_type(tl.uint8)) + 0, rdata.to(tl.pointer_type(tl.uint8)) + 512",
            },
            {"kind": "function_call", "callee": "layer", "arguments": "rdata.to(tl.pointer_type(tl.uint8)) + 512"},
        ],
    }
    attached = attach_hexagon_rdata_chunks(descriptor, chunks, emit_table=True, report_chunks=True)
    assert attached["entry_events"][0].get("finished_rdata_chunks") is None
    assert attached["entry_events"][1]["finished_rdata_chunks"] == [0]
    assert attached["entry_events"][2].get("finished_rdata_chunks") is None
    assert attached["rdata_chunk_table_words"][1] == len(chunks)
