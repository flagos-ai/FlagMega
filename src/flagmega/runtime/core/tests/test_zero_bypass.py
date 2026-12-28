# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Guard the runtime boundary against model-specific launch interception."""

import importlib.util


def test_mr100_uses_the_standard_backend_without_runtime_adapters():
    assert importlib.util.find_spec("flagmega.runtime.backends.triton.mr100") is None
    assert importlib.util.find_spec("flagmega.runtime.backends.triton.mr100_adapters") is None
