# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.core.codegen.triton.families.selection.loader import (
    portable_triton_implementation_model, )


def test_catalog_exposes_physical_knobs_but_not_semantic_weight_geometry():
    model = portable_triton_implementation_model()

    quantized = model.implementation("tir.quantized_matmul.portable")
    assert quantized is not None
    assert dict(quantized.parameters) == {"tile_n": 16}
    dense = model.implementation("tir.dense_matmul.scalar_gemv")
    assert dict(dense.parameters) == {"block_k": 128, "tile_n": 1}


def test_previously_hidden_tiles_are_owned_by_the_implementation_catalog():
    model = portable_triton_implementation_model()

    embedding = model.implementation("tir.embedding.decode")
    norm = model.implementation("tir.rms_norm.portable")
    tensor_load = model.implementation("tir.distributed_boxing.tensor_load")
    tensor_store = model.implementation("tir.distributed_boxing.tensor_store")
    assert embedding is not None
    assert norm is not None
    assert tensor_load is not None
    assert tensor_store is not None
    assert embedding.parameters["elements_per_program"] == 16
    assert norm.parameters["block_size"] == 128
    assert tensor_load.parameters["tile"] == 1024
    assert tensor_store.parameters["tile"] == 1024
