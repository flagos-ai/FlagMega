# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import SimpleNamespace

import pytest

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.compiler.core.codegen.cpp.renderer import _cpp_block_threads
from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import _function

from flagmega.compiler.core.codegen.cpp.tests.spacemit_support import _Graph, _silu


def test_cpp_launch_uses_saved_iluvatar_warp_count():
    descriptor = {"platform": "iluvatar", "num_warps": 4}
    capability = SimpleNamespace(warp_size=64, max_threads_per_block=1024)
    assert _cpp_block_threads(descriptor, capability, CppCodegenConfig()) == 256
    assert _cpp_block_threads(descriptor, capability, CppCodegenConfig(block_threads=512)) == 512


def test_k3_projects_each_verified_call_and_its_intermediate():
    graph = _Graph()
    _silu(graph)
    binding = graph.binding()
    before = deepcopy(binding)
    function = _function("main", {"main": binding}, {"tokens": "dim_tokens"})
    statements = function["statements"]
    assert [call["kernel"] for call in statements] == ["silu", "mul"]
    assert statements[0]["values"][1][1:-1] in statements[1]["values"][0]
    assert binding == before


@pytest.mark.parametrize(("calls", "expected"), [
    ([], []),
    ([{"family": "embedding", "variant": "decode", "weight_encoding": "Q6_K"}],
     ["embedding-panels/v1", "valid-rows/v1"]),
    ([{"family": "embedding", "variant": "decode", "weight_encoding": "Q8_0"},
      {"family": "embedding", "variant": "decode", "weight_encoding": "Q4_0"}], ["valid-rows/v1"]),
    ([{"family": "gdn_recurrent", "variant": "persistent"}], ["valid-rows/v1"]),
    ([{"family": "gdn_recurrent", "variant": "unrecognized"}], []),
])
def test_hexagon_capability_uses_selected_kernel_contracts(calls, expected):
    from flagmega.compiler.core.codegen.cpp.platforms.hexagon.launch import launch_flags

    before = deepcopy(calls)
    assert launch_flags(calls) == expected
    assert calls == before
