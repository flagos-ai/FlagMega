# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


# Shared pytest fixtures for descriptor code generation tests.

import pytest

from flagmega import ir as fm
from tests.codegen.triton.descriptors.projection_fixtures import (
    _packed_descriptor_pipeline_module as _packed_descriptor_pipeline_module,
    _packed_glu_descriptor_pipeline_module as _packed_glu_descriptor_pipeline_module,
    _two_call_descriptor_module as _two_call_descriptor_module,
)
from tests.codegen.triton.descriptors.norm_qkv_fixtures import (
    _packed_norm_stats_pipeline_module as _packed_norm_stats_pipeline_module,
    _packed_qkv_mma_pipeline_module as _packed_qkv_mma_pipeline_module,
)


@pytest.fixture(scope="module")
def packed_qkv_mma_aligned_pipeline_module():
    from dataclasses import replace
    from flagmega.targets import NvidiaSm90Target
    from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model

    model = portable_triton_implementation_model()
    model = replace(
        model, implementations=tuple(
            replace(
                implementation, shared_workspaces=tuple(
                    replace(value, alignment_bytes=max(value.alignment_bytes, 2048)) if value.
                    matrix_compatible else value
                    for value in implementation.shared_workspaces))
            for implementation in model.implementations))
    return _packed_qkv_mma_pipeline_module(target=NvidiaSm90Target(triton_implementation_model=model))


@pytest.fixture(scope="module")
def packed_qkv_mma_descriptor_table_pipeline_module() -> fm.IRModule:
    return _packed_qkv_mma_pipeline_module("tir.qkv_parallel_linear."
                                           "packed_partial_mma_descriptor_table_smem_pipeline")


@pytest.fixture
def two_call_descriptor_module():
    return _two_call_descriptor_module


@pytest.fixture
def compile_packed_projection():
    return _packed_descriptor_pipeline_module


@pytest.fixture(scope="module")
def packed_descriptor_pipeline_module():
    return _packed_descriptor_pipeline_module()


@pytest.fixture(scope="module")
def packed_descriptor_table_pipeline_module():
    return _packed_descriptor_pipeline_module("tir.dense_matmul."
                                              "packed_tensor_descriptor_table_smem_pipeline_gemv")


@pytest.fixture(scope="module")
def packed_glu_descriptor_pipeline_module():
    return _packed_glu_descriptor_pipeline_module()


@pytest.fixture(scope="module")
def packed_glu_portable_pipeline_module():
    return _packed_glu_descriptor_pipeline_module("tir.dense_matmul_glu.packed_k_major_gemv_tn16")


@pytest.fixture(scope="module")
def packed_glu_direct_lhs_descriptor_pipeline_module():
    return _packed_glu_descriptor_pipeline_module("tir.dense_matmul_glu.packed_tensor_descriptor_smem_pipeline_gemv")


@pytest.fixture(scope="module")
def packed_glu_inline_descriptor_pipeline_module():
    return _packed_glu_descriptor_pipeline_module("tir.dense_matmul_glu."
                                                  "packed_tensor_descriptor_smem_pipeline_inline_gemv")


@pytest.fixture(scope="module")
def packed_glu_paired_inline_descriptor_pipeline_module():
    return _packed_glu_descriptor_pipeline_module("tir.dense_matmul_glu."
                                                  "packed_tensor_descriptor_paired_smem_pipeline_inline_gemv")


@pytest.fixture(scope="module")
def packed_glu_paired_table_inline_descriptor_pipeline_module():
    return _packed_glu_descriptor_pipeline_module("tir.dense_matmul_glu."
                                                  "packed_tensor_descriptor_table_paired_smem_pipeline_inline_gemv")


@pytest.fixture(scope="module")
def packed_glu_paired_full_lhs_descriptor_pipeline_module():
    return _packed_glu_descriptor_pipeline_module("tir.dense_matmul_glu."
                                                  "packed_tensor_descriptor_paired_smem_pipeline_full_lhs_gemv")


@pytest.fixture(scope="module")
def packed_glu_full_lhs_inline_descriptor_pipeline_module():
    return _packed_glu_descriptor_pipeline_module("tir.dense_matmul_glu."
                                                  "packed_tensor_descriptor_smem_pipeline_full_lhs_inline_gemv")


@pytest.fixture(scope="module")
def packed_norm_stats_descriptor_pipeline_module():
    return _packed_norm_stats_pipeline_module("tir.dense_matmul."
                                              "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats")


@pytest.fixture(scope="module")
def packed_norm_stats_descriptor_table_pipeline_module():
    return _packed_norm_stats_pipeline_module("tir.dense_matmul."
                                              "packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats")


@pytest.fixture(scope="module")
def packed_norm_stats_portable_pipeline_module():
    return _packed_norm_stats_pipeline_module("tir.dense_matmul.packed_k_major_gemv_norm_stats")


@pytest.fixture(scope="module")
def packed_qkv_mma_pipeline_module():
    return _packed_qkv_mma_pipeline_module()


@pytest.fixture(scope="module")
def packed_qkv_simt_pipeline_module():
    return _packed_qkv_mma_pipeline_module(
        "tir.qkv_parallel_linear.packed_gemv_smem_pipeline",
        output_partition=True,
    )
