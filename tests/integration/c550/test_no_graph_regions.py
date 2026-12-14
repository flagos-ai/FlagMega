# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicitly admitted C550 ordinary regions, not a performance test."""
from dataclasses import replace
import os

import pytest

from tests.integration.c550.test_ordinary_decode import _bytes, _device


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get('FLAGMEGA_TEST_C550_REGIONS') != '1', reason='requires an independently reserved C550')
def test_bf16_two_host_regions_match_baseline(tmp_path):
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions
    from flagmega.runtime import load
    from tests.passes.tir.test_metax_local_regions import _build_two_add_imported

    torch = _device()
    graph = _build_two_add_imported(128)
    stream = torch.cuda.Stream(device=0)
    a = (torch.arange(128, dtype=torch.float32) % 11 - 5).to(torch.bfloat16).reshape(1,128)
    b = (torch.arange(128, dtype=torch.float32) % 23 - 11).to(torch.bfloat16).reshape(1,128)
    ref = (a + b) + b
    results = []
    for enabled in (False, True):
        c = Compiler(CompileOptions(target='metax-c550', codegen_backend='triton'))
        ir = c.compile(graph).module
        if enabled:
            ir = replace(ir, metadata={**ir.metadata, 'metax_no_graph_regions': True})
        path = write_artifact(ir, tmp_path / str(enabled), target='metax-c550', emit_executable=True)
        rt = load(path, device='cuda:0')
        assert len(rt.codegen['kernels']) == 2 and all(not k['requires_grid_wide_sync'] for k in rt.codegen['kernels'])
        try:
            with torch.cuda.stream(stream):
                x, y = a.cuda(), b.cuda()
                out = torch.empty_like(x)
                rt.prepare(x, y, output=out)
                rt.run_into(out, x, y)
            stream.synchronize()
            results.append(_bytes(out))
        finally:
            rt.close()
    assert torch.equal(results[0], results[1]) and torch.equal(results[1], _bytes(ref))
