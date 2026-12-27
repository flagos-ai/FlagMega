# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Triton catalog."""

from dataclasses import replace

from flagmega.abi.programs.shared_pipeline import bound_transfer_pipeline_to_shared_memory
from flagmega.codegen.triton.catalogs.recurrent.gdn import gdn_sm120_implementations
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import implementations as projections
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.renderers.sampling.platforms.nvidia.sm120.greedy_sample import (
    IMPLEMENTATION as GREEDY_SAMPLE,
)


def _sm120_quantized_and_attention_implementations():
    return (
        TritonImplementation(
            "tir.quantized_matmul.nvidia_dp4a",
            "quantized_matmul",
            "nvidia_dp4a",
            {"tile_n": 4, "compute_num_warps": 4},
            contract={"standalone_tasks": True, "requires_feature": "dp4a", "weight_encoding": "iq4_xs"},
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantized_matmul.nvidia_dp4a_q8",
            "quantized_matmul",
            "nvidia_dp4a_q8",
            {},
            contract={
                "standalone_tasks": True, "requires_feature": "dp4a",
                "weight_encoding": "iq4_xs", "activation_encoding": "q8_1",
            },
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantized_matmul.nvidia_dp4a_q8_glu",
            "quantized_matmul",
            "nvidia_dp4a_q8_glu",
            {},
            contract={
                "standalone_tasks": True, "requires_feature": "dp4a",
                "weight_encoding": "iq4_xs", "activation_encoding": "q8_1",
                "fusion_role": "gate_up_glu", "fusion_kinds": ("paired_glu",),
            },
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantize_q8_1.sm120_dynamic",
            "quantize_q8_1",
            "sm120_dynamic",
            {},
            contract={"standalone_tasks": True, "requires_feature": "dp4a", "fusion_kinds": ("quantize_q8_1",)},
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantize_q8_1.sm120_rms_norm_q8",
            "quantize_q8_1",
            "sm120_rms_norm_q8",
            {},
            contract={"standalone_tasks": True, "requires_feature": "dp4a", "fusion_kinds": ("rms_norm_q8_1",)},
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantize_q8_1.sm120_add_rms_norm_q8",
            "quantize_q8_1",
            "sm120_add_rms_norm_q8",
            {},
            contract={"standalone_tasks": True, "requires_feature": "dp4a", "fusion_kinds": ("add_rms_norm_q8_1",)},
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantized_matmul.sm120_nvfp4_mma",
            "quantized_matmul",
            "sm120_nvfp4_mma",
            {"tile_m": 64, "tile_n": 64, "tile_k": 128, "compute_num_warps": 4},
            contract={"standalone_tasks": True, "requires_feature": "fp4_mma", "weight_encoding": "nvfp4"},
            requires=("ptx", "wmma"),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantized_matmul.sm120_nvfp4_mma_w4a4",
            "quantized_matmul",
            "sm120_nvfp4_mma_w4a4",
            {"tile_m": 128, "tile_n": 128, "tile_k": 128},
            contract={
                "standalone_tasks": True, "requires_feature": "fp4_mma",
                "weight_encoding": "nvfp4", "activation_encoding": "nvfp4",
            },
            requires=("ptx", "wmma"),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantize_nvfp4.sm120_dynamic",
            "quantize_nvfp4",
            "sm120_dynamic",
            {},
            contract={"standalone_tasks": True, "requires_feature": "fp4_mma", "fusion_kinds": ("quantize_nvfp4",)},
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.quantized_matmul.sm120_nvfp4_gemv",
            "quantized_matmul",
            "sm120_nvfp4_gemv",
            {"tile_n": 4, "tile_k": 256},
            contract={"standalone_tasks": True, "requires_feature": "fp4_mma", "weight_encoding": "nvfp4"},
            requires=("ptx",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.ragged_paged_attention.sm120_flash",
            "ragged_paged_attention",
            "sm120_flash",
            {"tile_m": 32, "tile_n": 64},
            contract={"standalone_tasks": True, "requires_feature": "bf16_mma"},
            requires=("wmma",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.sdpa.sm120_flash",
            "sdpa",
            "sm120_flash",
            {"tile_m": 32, "tile_n": 64},
            contract={"standalone_tasks": True, "requires_feature": "bf16_mma"},
            requires=("wmma",),
            facts={"required_codegen_backend": "triton"},
        ),
        TritonImplementation(
            "tir.conv2d.sm120_implicit_gemm",
            "conv2d",
            "sm120_implicit_gemm",
            {},
            contract={"standalone_tasks": True, "requires_feature": "bf16_mma"},
            requires=("wmma",),
            facts={"required_codegen_backend": "triton"},
        ),
    )


def sm120_catalog(base, capability):
    implementations = tuple(
        bound_transfer_pipeline_to_shared_memory(value, capability)
        for value in (
            *base.implementations,
            *projections(),
            *gdn_sm120_implementations(),
            *_sm120_quantized_and_attention_implementations(),
            GREEDY_SAMPLE,
        )
    )
    preferences = {
        **base.preferences,
        "greedy_sample": ("tir.greedy_sample.sm120_two_pass", *base.preferences.get("greedy_sample", ())),
    }
    return replace(base, name="nvidia-sm120/v1", implementations=implementations, preferences=preferences)
