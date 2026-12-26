# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Weight-only staging does not constrain the owner's input K capacity."""

from dataclasses import replace
from functools import lru_cache

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.targets import NvidiaSm90Target

from .conftest import _packed_qkv_mma_pipeline_module
from .test_packed_qkv_n_tiles import check_exact_coordinates_and_partials, implementation_id, tiled_module


def direct_id(kind, descriptor):
    return implementation_id(kind, descriptor).removesuffix("_pipeline") + "_direct_pipeline"


@lru_cache(maxsize=None)
def direct_module(kind, descriptor, input_extent):
    target = NvidiaSm90Target()
    model = target.triton_implementation_model
    identity = direct_id(kind, descriptor)
    original = model.implementation(identity)
    assert original is not None
    # K=128 exercises a partial final transfer for local K=192, and transfers
    # larger than the input capacity for ragged/empty K owners.
    weight_stage = original.shared_workspaces[0]
    shape = ((1, ) if descriptor == "single" else ()) + (8, 8, 2, 64)
    candidate = replace(original, parameters={**original.parameters, "block_k": 128},
                        shared_workspaces=(replace(weight_stage, type=fm.tensor_type("bfloat16", (2, *shape))), ))
    target.triton_implementation_model = replace(
        model, implementations=tuple(candidate if value.id == identity else value for value in model.implementations))
    return _packed_qkv_mma_pipeline_module(identity, target=target, input_extent=input_extent,
                                           projection_widths=(2048, 384, 384), num_kv_heads=3)


@pytest.mark.parametrize("kind", ("gemv", "mma"))
@pytest.mark.parametrize("descriptor", ("single", "table"))
@pytest.mark.parametrize("input_extent", (384, 1536, 4096))
def test_direct_pipeline_describes_k_tail_without_padding_storage(kind, descriptor, input_extent):
    module = direct_module(kind, descriptor, input_extent)
    call, = (value for value in describe_tir_package(module)["render_calls"]
             if value["implementation"] == direct_id(kind, descriptor))
    assert call["direct_lhs"] is True
    assert call["local_k_capacity"] == {384: 64, 1536: 192, 4096: 512}[input_extent]
    assert call["num_k_tiles"] == (call["local_k_capacity"] + 127) // 128
    assert len(call["shared_workspaces"]) == 1
    assert not call["pipeline_consumer_workspaces"]
    request, = call["host_tensor_descriptor_requests"]
    shape = request["shape"] if descriptor == "single" else request["entries"][0]["shape"]
    assert shape[2 if descriptor == "single" else 1] * 16 == call["local_k_capacity"]
    model = NvidiaSm90Target().triton_implementation_model
    contract = model.implementation(direct_id(kind, descriptor)).contract
    assert "required_local_reduction_extent" not in contract
    assert "requires_uniform_full_input_reduction_tiles" not in contract
    assert direct_id(kind, descriptor) not in model.preferences["qkv_parallel_linear"]


@pytest.mark.parametrize("kind", ("gemv", "mma"))
@pytest.mark.parametrize("descriptor", ("single", "table"))
@pytest.mark.parametrize("input_extent", (384, 1536, 4096))
@pytest.mark.gpu
def test_direct_pipeline_exact_k_tiles_and_empty_owners(kind, descriptor, input_extent, tmp_path):
    module = direct_module(kind, descriptor, input_extent)
    check_exact_coordinates_and_partials(module, direct_id(kind, descriptor), (2048, 384, 384), input_extent, tmp_path)
