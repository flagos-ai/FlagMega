# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-major device weights retain canonical artifacts and closed readers."""

from dataclasses import FrozenInstanceError

import pytest

from flagmega.compiler.core.codegen.readonly_layout_policy import ReadonlyLayoutPolicy
from flagmega.errors import ArtifactError, CodegenError



def test_policy_is_immutable_and_typed():
    policy = ReadonlyLayoutPolicy()
    with pytest.raises(FrozenInstanceError):
        policy.kind = "other"
    for kwargs in ({"kind": "other"}, {"families": ["dense_matmul_glu"]}, {"families": ()}):
        with pytest.raises(CodegenError):
            ReadonlyLayoutPolicy(**kwargs)


def test_incompatible_shared_readonly_pool_fails_before_mapping():
    from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime as GeneratedTirCallGraphModule
    instance = GeneratedTirCallGraphModule.__new__(GeneratedTirCallGraphModule)
    instance.codegen = {"triton_readonly_device_layout": {"schema": "test"}}
    instance.manifest = {"rdata": {}}
    with pytest.raises(ArtifactError, match="Shared readonly.*device layout"):
        instance._load_rdata(None, "cpu", 0, shared_rdata=object())
