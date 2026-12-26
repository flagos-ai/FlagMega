# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode physical conventions used by existing backend package formats."""

from flagmega.abi.formats.iq4_xs_q8_1.contract import register_projection_variants
from flagmega.abi.package.provider import (
    LaunchPolicy,
    ProviderConventions,
    VectorCoreFields,
    register_provider_conventions,
)
from flagmega.abi.programs.contracts import VECTOR_CORE_PROGRAM_OPTIONS
from flagmega.codegen.host_policy import verify_cpp_codegen_content

MLP_DOWN = "sm120_mlp_down_v1"
MLP_DOWN_MULTIROW = "sm120_mlp_down_m6_v1"
MLP_DOWN_PREPARE = "sm120_q8_prepare_v1"
MLP_DOWN_PREPARE_MULTIROW = "sm120_q8_prepare_m6_v1"

MLP_DOWN_VARIANTS = {"iq4_q8_projection": MLP_DOWN, "q8_1_prepare": MLP_DOWN_PREPARE}


MLP_DOWN_MULTIROW_VARIANTS = {"iq4_q8_projection": MLP_DOWN_MULTIROW, "q8_1_prepare": MLP_DOWN_PREPARE_MULTIROW}

MLP_DOWN_ALL_VARIANTS = frozenset((*MLP_DOWN_VARIANTS.values(), *MLP_DOWN_MULTIROW_VARIANTS.values()))


def register_builtin_package_conventions():
    register_projection_variants(
        (MLP_DOWN, MLP_DOWN_MULTIROW),
        (MLP_DOWN_PREPARE, MLP_DOWN_PREPARE_MULTIROW),
    )
    register_provider_conventions(ProviderConventions(
        launches={
            "amd": LaunchPolicy(
                root_thread_floor=256, native_thread_floor=256, native_plan_field="amd_package_plan",
                block_stride_period=4096, block_stride_padding=256,
            ),
            "ascend": LaunchPolicy(vector_core=VectorCoreFields(
                selection_fields={key: f"ascend_{key}" for key in VECTOR_CORE_PROGRAM_OPTIONS},
                persistent_field="persistent_ascend",
                options_field="ascend_npu_options",
            )),
            "cpu": LaunchPolicy(root_single_warp=True),
            "hexagon": LaunchPolicy(root_threads=1),
            "iluvatar": LaunchPolicy(root_threads=1024),
            "nvidia": LaunchPolicy(projected_phases=True, programmatic_launch_minimum_major=9),
        },
        phase_roles={
            "sm120_chunked_wy": "chunked_wy",
            "sm120_token_scan": "token_scan",
            "sm120_paged_flash": "paged_flash",
            "sm120_prefill": "prepared_prefill",
            "sm120_mma": "phased_mma",
        },
        fixed_projection_architectures=frozenset({"sm120"}),
        layout_metadata_fields={
            "reused_expert_rank_workspace": "sm120_prefill_expert_norm_fused",
            "bounded_programmatic_launch": "nvidia_pdl",
        },
        launch_attestation_fields=("hexagon_execution_plan", "hexagon_launch_flags"),
        reserved_arguments=frozenset({
            "whole_head_sm90_core_v4", "whole_head_sm90_norm_v4", "whole_head_sm90_prep_v4",
            "whole_head_sm90_core_v5", "whole_head_sm90_norm_v5", "whole_head_sm90_prep_v5",
            "whole_head_sm90_state_load_v5",
        }),
        vectorized_q8_architectures=frozenset({"sm120"}),
        framework_devices={"host": "cpu"},
        verify_native_build=verify_cpp_codegen_content,
    ))
