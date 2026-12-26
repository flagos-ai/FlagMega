# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected TIR catalog restricted to templates rendered by the Hexagon C++ FTT backend."""

from __future__ import annotations

from dataclasses import replace

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import TritonImplementation

_NATIVE_ONLY_CPP = frozenset({"tir.block_fp8.simt", "tir.matmul_glu.simt"})
_MAX_WARPS = 4

_HEXAGON_IMPLEMENTATIONS = (
    TritonImplementation(
        "tir.quantized_matmul.cpu_native",
        "quantized_matmul",
        "cpu_native",
        {"tile_n": 16},
        contract={"activation_modes": ("none", "int16_block32", "fp16_hmx")},
        facts={"required_codegen_backend": "cpp"},
    ),
    TritonImplementation(
        "tir.routed_experts.hvx",
        "routed_experts",
        "hvx",
        {},
        contract={"routing": "softmax_top_k_renormalized"},
    ),
    TritonImplementation(
        "tir.dense_matmul.gemv_tn32",
        "dense_matmul",
        "gemv",
        {"block_k": 128, "tile_n": 32},
        contract={
            "supports_local_row_loop": True,
            "input_kind": "logical",
            "epilogue": "none",
            "vectorization_kind": "output_axis",
            "distribution_kind": "canonical",
        },
        facts={"portable_triton": True},
    ),
)


def hexagon_implementation_model(capability, *, template_available):
    """The portable catalog restricted to what the C++ (FTT) backend renders for Hexagon."""
    model = portable_triton_implementation_model()
    implementations = []
    for implementation in (*model.implementations, *_HEXAGON_IMPLEMENTATIONS):
        if implementation.id in _NATIVE_ONLY_CPP:
            implementation = replace(implementation, requires=())
        if implementation.family == "paged_attention_partial":
            implementation = replace(
                implementation,
                facts={**implementation.facts, "online_fp16_probabilities": True},
            )
        if (
            implementation.facts.get("host_tensor_descriptor")
            or implementation.transfer_pipeline is not None
            or implementation.shared_workspaces
            or not capability.supports(implementation.requires)
            or not template_available(implementation.family, implementation.variant, "hexagon", capability.arch)
        ):
            continue
        warps = implementation.parameters.get("compute_num_warps")
        if warps is not None and warps > _MAX_WARPS:
            implementation = replace(
                implementation,
                parameters={**implementation.parameters, "compute_num_warps": _MAX_WARPS},
            )
        implementations.append(implementation)
    supported = {value.id for value in implementations}
    preferences = {
        family: tuple(candidate for candidate in candidates if candidate in supported)
        for family, candidates in model.preferences.items()
    }
    dense = preferences["dense_matmul"]
    scalar = dense.index("tir.dense_matmul.gemv")
    preferences["dense_matmul"] = (*dense[:scalar], "tir.dense_matmul.gemv_tn32", *dense[scalar:])
    return replace(
        model,
        implementations=tuple(implementations),
        preferences={family: values for family, values in preferences.items() if values},
        name=f"{capability.target_name}-cpp/v1",
    )


__all__ = ["hexagon_implementation_model"]
