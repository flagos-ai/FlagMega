# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected TIR catalog restricted to templates rendered by the Hexagon C++ FTT backend."""

from __future__ import annotations

from dataclasses import replace

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule

_NATIVE_ONLY_CPP = frozenset({"tir.block_fp8.simt", "tir.matmul_glu.simt"})
_DEFAULT_MAX_WARPS = 4


def _hexagon_implementations(target_name: str):
    rule = lookup_schedule_rule(target_name, ScheduleProblem("matmul", m=1, n=32, k=128), variant="gemv_tn32")
    block_k = rule.candidate.tile_k if rule is not None else 128
    tile_n = rule.candidate.tile_n if rule is not None else 32
    return (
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
            {"block_k": block_k, "tile_n": tile_n},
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
    max_warps = getattr(capability, "max_warps_per_block", None) or _DEFAULT_MAX_WARPS
    implementations = []
    for implementation in (*model.implementations, *_hexagon_implementations(capability.target_name)):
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
        if warps is not None and warps > max_warps:
            implementation = replace(
                implementation,
                parameters={**implementation.parameters, "compute_num_warps": max_warps},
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
