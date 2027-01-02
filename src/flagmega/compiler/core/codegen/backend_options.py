# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate the built-in backend options shared by the compiler and artifact writer."""

from flagmega.abi.diagnostics.trace_schema import validate_cpp_operator_profile_mode, validate_triton_trace_schema
from flagmega.abi.native.config import validate_register_limit
from flagmega.compiler.core.codegen.readonly_layout_policy import validate_option as validate_readonly_layout_option
from flagmega.contracts.codegen import load_codegen_backend_registry
from flagmega.errors import CodegenError


def validate_triton_trace_option(config, *, target, codegen_backend="triton", emit_executable=True):
    if config is not None and (target != "nvidia-sm90" or codegen_backend != "triton" or not emit_executable):
        raise CodegenError("Typed diagnostic tracing requires an explicit NVIDIA SM90 Triton executable.")
    validate_triton_trace_schema(config)


def validate_cpp_operator_profile_option(mode, *, target, codegen_backend="cpp", emit_executable=True, protocol=None):
    if mode is not None and codegen_backend == "cpp" and emit_executable:
        backend = load_codegen_backend_registry().get(codegen_backend)
        accepts_profile = getattr(backend, "accepts_operator_profile", None)
        if accepts_profile is not None and accepts_profile(mode, target=target, protocol=protocol):
            return
    if mode is not None and (target != "nvidia-sm120" or codegen_backend != "cpp" or not emit_executable):
        raise ValueError(
            "CPP operator profiling requires a supported mode matching its target and executable C++ output."
        )
    validate_cpp_operator_profile_mode(mode)


def validate_cli_operator_profile(mode, *, target, protocol, codegen_backend, emit_executable):
    try:
        validate_cpp_operator_profile_option(
            mode, target=target, codegen_backend=codegen_backend, emit_executable=emit_executable, protocol=protocol,
        )
    except ValueError as error:
        raise CodegenError(str(error)) from error


def validate_cpp_max_registers(
    value: int | None, *, target: str, codegen_backend: str = "cpp",
    emit_executable: bool = True,
) -> None:
    """Reject unsupported resource requests before compilation or output writes."""
    if value is None:
        return
    validate_register_limit(value)
    if (codegen_backend != "cpp" or not emit_executable
            or str(target) not in {"nvidia-sm89", "nvidia-sm90", "nvidia-sm120"}):
        raise CodegenError(
            "cpp_max_registers requires an executable NVIDIA C++ artifact."
        )


def validate_builtin_options(backend_options, *, target, backend, emit_executable):
    context = dict(target=target, codegen_backend=backend, emit_executable=emit_executable)
    validate_cpp_max_registers(backend_options.get("cpp_max_registers"), **context)
    validate_cpp_operator_profile_option(backend_options.get("cpp_operator_profile"), **context)
    validate_triton_trace_option(backend_options.get("triton_trace"), **context)
    readonly = backend_options.get("readonly_layout_policy")
    if readonly is not None:
        validate_readonly_layout_option(readonly, **context)
