# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode physical conventions used by existing backend package formats."""

from collections.abc import Mapping

from flagmega.abi.formats.iq4_xs_q8_1.contract import register_projection_variants
from flagmega.abi.native.host_worker_policy import (
    HOST_EXECUTION_POLICY,
    HOST_WORKER_EXECUTION_POLICY,
    codegen_content_sha256,
    validate_host_execution_policy,
    validate_weight_quantization_contract,
)
from flagmega.abi.package.provider import (
    LaunchPolicy,
    ProviderConventions,
    VectorCoreFields,
    register_provider_conventions,
)
from flagmega.abi.programs.contracts import VECTOR_CORE_PROGRAM_OPTIONS


def register_builtin_package_conventions():
    register_projection_variants(
        ("sm120_mlp_down_v1", "sm120_mlp_down_m6_v1"),
        ("sm120_q8_prepare_v1", "sm120_q8_prepare_m6_v1"),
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


def verify_cpp_codegen_content(codegen: Mapping[str, object], *, target: str) -> None:
    declared_hash = codegen.get("codegen_content_sha256")
    if declared_hash is not None and declared_hash != codegen_content_sha256(codegen):
        raise ValueError("C++ codegen content hash does not match its descriptor and build contract.")
    if target != "cpu-aarch64":
        return
    if not isinstance(declared_hash, str) or len(declared_hash) != 64:
        raise ValueError("CPU Artifact requires a codegen content hash; rebuild it with the current backend.")
    contract = codegen.get("cpu_execution")
    if not isinstance(contract, Mapping):
        raise ValueError("CPU Artifact is missing its execution and ISA contract; rebuild it with the current backend.")
    if contract.get("schema") != "flagmega.cpu-execution/v1":
        raise ValueError("Unsupported CPU Artifact execution contract schema.")
    policy = contract.get("execution_policy")
    if policy not in {HOST_EXECUTION_POLICY, "cpu-worker/v1"}:
        raise ValueError(f"Unsupported CPU Artifact execution policy {policy!r}.")
    normalized = HOST_EXECUTION_POLICY if policy == HOST_EXECUTION_POLICY else HOST_WORKER_EXECUTION_POLICY
    try:
        _, worker_count = validate_host_execution_policy(normalized, contract.get("worker_count"))
    except ValueError as error:
        raise ValueError(f"Invalid CPU Artifact worker contract: {error}") from error
    if contract.get("worker_count") not in (None, worker_count):
        raise ValueError("CPU Artifact worker_count is inconsistent with its execution policy.")
    if policy == "cpu-worker/v1" and contract.get("worker_count") != worker_count:
        raise ValueError("CPU worker Artifact requires an explicit worker_count.")
    if contract.get("target_architecture") != "aarch64":
        raise ValueError("CPU Artifact target architecture must be aarch64.")
    quantization = validate_weight_quantization_contract(
        contract.get("weight_quantization"), normalized
    )
    if quantization != contract.get("weight_quantization"):
        raise ValueError(
            "CPU Artifact weight quantization is inconsistent with its execution policy."
        )
    required_isa = contract.get("required_isa")
    if required_isa not in ([], ["sve2", "svebf16"]):
        raise ValueError("CPU Artifact declares an unsupported ISA requirement set.")
    _verify_cpu_build_contract(contract, codegen, required_isa)


def _verify_cpu_build_contract(contract, codegen, required_isa):
    # The compiler family and the contraction flag are part of the numerical
    # contract: a rebuilt Artifact that changes either one has to be treated as
    # a new kernel, not a reload of the validated one.
    if contract.get("compiler_family") not in ("clang", "gcc"):
        raise ValueError("CPU Artifact does not name a clang or gcc compiler family; "
                         "rebuild it with the current backend.")
    if contract.get("fp_contract") != "off":
        raise ValueError("CPU Artifact was built with floating-point contraction; rebuild it with the current backend.")
    bf16_dot = contract.get("bf16_dot")
    baseline = ("neon-rno", "neon-fmla")
    sve = ("scalar", "sve-bfdot-rno", "neon-fmla", "sve-bfdot")
    if bf16_dot not in (*baseline, *sve):
        raise ValueError("CPU Artifact declares an unsupported BF16 dot path.")
    # The dot path names the code in the library, so it has to agree with the
    # ISA the library was compiled for.
    if bf16_dot not in (sve if required_isa else baseline):
        raise ValueError(
            "CPU Artifact declares SVE2/BF16 but not an SVE dot path."
            if required_isa else
            "CPU Artifact declares an SVE dot path but portable ARM64."
        )
    provenance = codegen.get("build_provenance")
    argv = provenance.get("argv") if isinstance(provenance, Mapping) else None
    if not isinstance(argv, list) or not argv or any(not isinstance(value, str) for value in argv):
        raise ValueError("CPU Artifact requires the complete C++ compiler command.")
    if any(flag not in argv for flag in ("-ffp-contract=off",)):
        raise ValueError("CPU Artifact was not compiled without floating-point contraction; "
                         "rebuild it with the current backend.")
    compiler = provenance.get("compiler") if isinstance(provenance, Mapping) else None
    version = str(compiler.get("version", "")) if isinstance(compiler, Mapping) else ""
    family = contract.get("compiler_family")
    if (family == "clang") != ("clang" in version.lower()):
        raise ValueError("CPU Artifact compiler family does not match its build provenance.")
    # Dynamic int8 activations are part of the numerical contract: the manifest
    # mode and the -DFTT_CPU_INT8_ACTIVATIONS macro in the build command must
    # agree, so a tampered manifest cannot relabel a BF16 build as int8.
    activation_quantization = contract.get("activation_quantization")
    if activation_quantization not in (None, "dynamic_int8"):
        raise ValueError("CPU Artifact declares an unsupported activation quantization mode.")
    if (activation_quantization == "dynamic_int8") != ("-DFTT_CPU_INT8_ACTIVATIONS" in argv):
        raise ValueError("CPU Artifact activation quantization is inconsistent with its build command; "
                         "rebuild it with the current backend.")
