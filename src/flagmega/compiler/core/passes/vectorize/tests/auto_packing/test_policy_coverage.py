# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.core.passes.vectorize.packing import FttPackingPolicy


def test_packing_policy_identity_is_machine_independent():
    identity = FttPackingPolicy(vector_bytes=16, k_pack=2).identity.lower()

    assert identity.startswith("pyftt-auto-packing/")
    assert "sm90" not in identity
    assert "qwen" not in identity
