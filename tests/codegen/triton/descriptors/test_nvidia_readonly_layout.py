# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-major device weights retain canonical artifacts and closed readers."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import json
from types import SimpleNamespace

import pytest

from flagmega.codegen.readonly_layout_policy import ReadonlyLayoutPolicy
from flagmega.codegen.triton import describe_tir_package
from flagmega.codegen.triton.renderer import render_triton_package
from flagmega.codegen.triton.layout.platforms.nvidia.readonly_layout import (
    plan_readonly_layout,
    validate_layout_data,
)
from flagmega.errors import ArtifactError, CodegenError

from .conftest import _packed_glu_descriptor_pipeline_module


def test_policy_is_immutable_and_typed():
    policy = ReadonlyLayoutPolicy()
    with pytest.raises(FrozenInstanceError):
        policy.kind = "other"
    for kwargs in ({"kind": "other"}, {"families": ["dense_matmul_glu"]}, {"families": ()}):
        with pytest.raises(CodegenError):
            ReadonlyLayoutPolicy(**kwargs)


def test_incompatible_shared_readonly_pool_fails_before_mapping():
    from flagmega.runtime.core.module import GeneratedTirCallGraphModule
    instance = GeneratedTirCallGraphModule.__new__(GeneratedTirCallGraphModule)
    instance.codegen = {"triton_readonly_device_layout": {"schema": "test"}}
    instance.manifest = {"rdata": {}}
    with pytest.raises(ArtifactError, match="Shared readonly.*device layout"):
        instance._load_rdata(None, "cpu", 0, shared_rdata=object())
