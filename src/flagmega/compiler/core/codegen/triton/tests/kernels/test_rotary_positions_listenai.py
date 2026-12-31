# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ListenAI rotary position lowering keeps logarithms out of the device AST."""

import inspect
import math

import pytest

from flagmega.compiler.core.codegen.triton.programs.kernel_bundler import bundle_triton_kernel_imports
from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry


def test_rotary_positions_uses_host_constant_for_log_theta():
    pytest.importorskip("triton")
    from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.listenai.nebula.rotary_positions import (
        rotary_positions_exp2_kernel,
    )

    call = {
        "family": "rotary_positions", "variant": "portable", "symbol": "rotary_positions_test",
        "signature": "positions, cos, sin", "positions": "positions", "cos": "cos", "sin": "sin", "rows": "4",
        "width": 32, "tile": 32, "theta": "10000.0", "log_theta": repr(math.log(10000.0)),
        "scale": "1.0", "accurate": True, "frequencies": (), "frequencies_tuple": (),
        "log2_theta": repr(math.log2(10000.0)), "table": None, "has_table": False,
        "positions_in_table": 0,
    }
    registry = TritonTemplateRegistry()
    source = registry.render(
        "kernels/attention/rotary_positions/platforms/listenai/nebula/portable.py.jinja",
        {"render_calls": (call,)},
    )
    bundled = bundle_triton_kernel_imports(source)
    kernel_src = inspect.getsource(rotary_positions_exp2_kernel.fn)

    assert "rotary_positions_exp2_kernel" in source
    for text in (source, bundled, kernel_src):
        assert "tl.log(" not in text
        assert "tl.exp(" not in text
    assert "tl.exp2(" in kernel_src
    assert "tl.exp2(" in bundled
