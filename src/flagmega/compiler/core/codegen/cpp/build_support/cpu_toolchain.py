# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cpu toolchain."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from flagmega.compiler.core.codegen.backend_options import validate_cpp_max_registers as validate_cpp_max_registers
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import CppToolchain
from flagmega.compiler.core.codegen.host_policy import (
    CPU_DOT_MODELS,
    CPU_EXECUTION_POLICY,
    CPU_HARDWARE_DOT,
    CPU_NEON_LANE_DOT,
    CPU_NEON_RNO_DOT,
    CPU_NUMERICS_FLAGS,
    CPU_REFERENCE_DOT,
    CPU_SCALAR_RNO_DOT,
    CPU_SVE_LANE_DOT,
    CPU_SVE_RNO_DOT,
    validate_cpu_execution_policy,
    validate_weight_quantization_contract,
)
from flagmega.errors import CodegenError

CPU_GENERIC_ARCH_FLAG = "-march=armv8-a"
CPU_SVE_ARCH_FLAG = "-march=armv9.2-a+sve2+bf16"


def validate_cpu_dot_model(model: object) -> str:
    if model not in CPU_DOT_MODELS:
        raise ValueError(
            "FLAGMEGA_CPU_DOT_MODEL must be one of "
            f"{', '.join(CPU_DOT_MODELS)}, got {model!r}."
        )
    return model


def cpu_aarch64_toolchain() -> CppToolchain:
    """A plain host C++ compiler dressed as the CPU target's device toolchain.

    Portable ARM64 is the default. SVE2/BF16 must be requested explicitly with
    ``FLAGMEGA_CPU_ARCH_FLAG`` so an Artifact's ISA contract never depends
    implicitly on the build host.
    """
    override = os.environ.get("FLAGMEGA_CPU_CXX")
    if override:
        compiler = Path(shutil.which(override) or override).absolute()
    else:
        compiler = None
        for name in ("clang++", "g++", "c++"):
            found = shutil.which(name)
            if found:
                compiler = Path(found).absolute()
                break
        if compiler is None:
            compiler = Path("clang++")
    arch_flag = os.environ.get("FLAGMEGA_CPU_ARCH_FLAG", CPU_GENERIC_ARCH_FLAG)
    flags = [arch_flag, "-fopenmp", *CPU_NUMERICS_FLAGS]
    if os.environ.get("FLAGMEGA_CPU_SVE_DOT", "0") != "1":
        flags.append("-DFTT_CPU_NO_SVE_DOT")
    if os.environ.get("FLAGMEGA_CPU_INT8_ACTIVATIONS", "0") == "1":
        flags.append("-DFTT_CPU_INT8_ACTIVATIONS")
    if validate_cpu_dot_model(os.environ.get("FLAGMEGA_CPU_DOT_MODEL", CPU_HARDWARE_DOT)) \
            == CPU_REFERENCE_DOT:
        flags.append("-DFTT_CPU_DOT_RNO")
    return CppToolchain(
        name="cpu-aarch64",
        compiler=compiler,
        target_flags=tuple(flags),
        link_flags=(),
        arch_define="FTT_ARCH_CPU",
    )


def cpu_compiler_family(compiler: Path) -> str:
    """Name the compiler family whose codegen rules the Artifact's numerics."""
    version = subprocess.run(
        [str(compiler), "--version"], capture_output=True, text=True, check=False,
    )
    if version.returncode != 0:
        raise CodegenError(
            f"Cannot identify C++ compiler {compiler}: {version.stderr.strip()}"
        )
    text = version.stdout
    if "clang" in text.lower():
        return "clang"
    if "free software foundation" in text.lower() or "g++" in text.lower():
        return "gcc"
    raise CodegenError(
        f"C++ compiler {compiler} is neither clang nor gcc; its floating-point "
        "codegen is not part of the CPU numerical contract."
    )


def cpu_execution_contract(toolchain: CppToolchain, module=None) -> dict[str, object]:
    if any(flag not in toolchain.target_flags for flag in CPU_NUMERICS_FLAGS):
        raise CodegenError(
            "CPU Artifacts must be built without floating-point contraction "
            f"({', '.join(CPU_NUMERICS_FLAGS)})."
        )
    arch_flags = tuple(
        flag for flag in toolchain.target_flags
        if flag.startswith("-march=") or flag.startswith("-mcpu=")
    )
    if len(arch_flags) != 1 or arch_flags[0] not in {
        CPU_GENERIC_ARCH_FLAG,
        CPU_SVE_ARCH_FLAG,
    }:
        raise CodegenError(
            "CPU Artifacts require either portable -march=armv8-a or explicit "
            "-march=armv9.2-a+sve2+bf16; native and unclassified ISA builds are "
            "not admissible."
        )
    probe = subprocess.run(
        [str(toolchain.compiler), *toolchain.target_flags,
         "-dM", "-E", "-x", "c++", "/dev/null"],
        capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0:
        raise CodegenError(
            f"Cannot identify the CPU Artifact ISA contract: {probe.stderr.strip()}"
        )
    sve_bf16 = (
        "__ARM_FEATURE_SVEBF16" in probe.stdout
        or "__ARM_FEATURE_SVE_BF16" in probe.stdout
    )
    if arch_flags[0] == CPU_SVE_ARCH_FLAG and (
        "__ARM_FEATURE_SVE2" not in probe.stdout or not sve_bf16
    ):
        raise CodegenError("The explicit CPU SVE2/BF16 build did not expose the required compiler features.")
    required_isa = [] if arch_flags[0] == CPU_GENERIC_ARCH_FLAG else ["sve2", "svebf16"]
    sve_dot = (
        arch_flags[0] == CPU_SVE_ARCH_FLAG
        and "__ARM_FEATURE_SVE" in probe.stdout
        and "-DFTT_CPU_NO_SVE_DOT" not in toolchain.target_flags
    )
    rno = "-DFTT_CPU_DOT_RNO" in toolchain.target_flags
    if sve_dot:
        bf16_dot = CPU_SVE_RNO_DOT if rno else CPU_SVE_LANE_DOT
    elif arch_flags[0] == CPU_SVE_ARCH_FLAG:
        bf16_dot = CPU_SCALAR_RNO_DOT if rno else CPU_NEON_LANE_DOT
    else:
        bf16_dot = CPU_NEON_RNO_DOT if rno else CPU_NEON_LANE_DOT
    metadata = getattr(module, "metadata", {})
    policy, worker_count = validate_cpu_execution_policy(
        metadata.get("execution_policy", CPU_EXECUTION_POLICY),
        metadata.get("worker_count"),
    )
    quantization = validate_weight_quantization_contract(
        metadata.get("weight_quantization"), policy
    )
    # Native GGUF weights may consume int8 activations (the llama.cpp numerics).
    int8_activations = "-DFTT_CPU_INT8_ACTIVATIONS" in toolchain.target_flags
    return {
        "schema": "flagmega.cpu-execution/v1",
        "execution_policy": policy,
        "worker_count": worker_count,
        **({"weight_quantization": quantization} if quantization else {}),
        **({"activation_quantization": "dynamic_int8"} if int8_activations else {}),
        "target_architecture": "aarch64",
        "required_isa": required_isa,
        "arch_flag": arch_flags[0],
        "compiler_family": cpu_compiler_family(toolchain.compiler),
        "fp_contract": "off",
        "bf16_dot": bf16_dot,
    }
