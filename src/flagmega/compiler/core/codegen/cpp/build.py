# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build."""

from __future__ import annotations

import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from flagmega.compiler.core.codegen.backend_options import validate_cpp_max_registers as validate_cpp_max_registers
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import _HEXAGON_BUILD_DEFAULTS, CppToolchain
from flagmega.compiler.core.codegen.cpp.platforms.hexagon.dispatch_source import _HEXAGON_DISPATCH as _HEXAGON_DISPATCH
from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import TARGET as K3_TARGET
from flagmega.compiler.core.codegen.host_policy import (
    CPU_BF16_DOTS,
    CPU_COMPILER_FAMILIES,
    CPU_DOT_MODELS,
    CPU_GENERIC_DOTS,
    CPU_HARDWARE_DOT,
    CPU_NEON_LANE_DOT,
    CPU_NEON_RNO_DOT,
    CPU_NUMERICS_FLAGS,
    CPU_REFERENCE_DOT,
    CPU_SCALAR_RNO_DOT,
    CPU_SVE_DOTS,
    CPU_SVE_LANE_DOT,
    CPU_SVE_RNO_DOT,
)
from flagmega.errors import CodegenError


def resolve_toolchain(target: str) -> CppToolchain:

    try:
        factory = _TOOLCHAINS[str(target)]
    except KeyError as error:
        raise CodegenError(
            f"The C++ backend has no device toolchain for target {target!r}; "
            f"known targets: {sorted(_TOOLCHAINS)}."
        ) from error
    toolchain = factory()
    if not toolchain.compiler.is_file():
        raise CodegenError(
            f"C++ backend device compiler {toolchain.compiler} is missing. Set "
            "ROCM_PATH/HIP_PATH/FLAGMEGA_HIPCC for AMD, CUDA_HOME/CUDA_PATH for NVIDIA, "
            "COREX_HOME for Iluvatar, or HEXAGON_TOOLS_ROOT for Hexagon if the toolchain is installed elsewhere."
        )
    return toolchain


def build_cpp_package(
    source: str | Path,
    output: str | Path,
    *,
    target: str,
    max_registers_per_thread: int | None = None,
    build_provenance: dict[str, object] | None = None,
) -> Path:
    """Compile one generated source into a shared library and return its path."""

    from flagmega.compiler.core.codegen.cpp.build_support.toolchain import cpp_include_dirs

    validate_cpp_max_registers(max_registers_per_thread, target=target)
    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    if not source_path.is_file():
        raise CodegenError(f"Generated C++ source {source_path} is missing.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if target == ESP32P4_TARGET:
        from flagmega.compiler.core.codegen.cpp.platforms.espressif.esp32p4.build import build_runner

        provenance = {} if build_provenance is None else build_provenance
        return build_runner(source_path, output_path, cpp_include_dirs(), provenance)
    if target == K3_TARGET:
        from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.build import build_library

        provenance = {} if build_provenance is None else build_provenance
        return build_library(source_path, output_path, cpp_include_dirs(), provenance)
    toolchain = resolve_toolchain(target)
    command = toolchain.command(
        source_path, output_path, max_registers_per_thread=max_registers_per_thread)
    if build_provenance is not None:
        version = subprocess.run(
            [str(toolchain.compiler), "--version"], capture_output=True, text=True, check=False)
        if version.returncode != 0:
            raise CodegenError(f"Cannot identify C++ compiler {toolchain.compiler}: {version.stderr.strip()}")
        build_provenance.update(
            argv=list(command), compiler={
                "path": str(toolchain.compiler), "realpath": str(toolchain.compiler.resolve()),
                "sha256": hashlib.sha256(toolchain.compiler.read_bytes()).hexdigest(),
                "version": version.stdout.strip(),
            }, started_UTC=datetime.now(timezone.utc).isoformat())
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_provenance is not None:
        build_provenance.update(
            actual_exit_code=result.returncode,
            stdout=result.stdout, stderr=result.stderr,
            completed_UTC=datetime.now(timezone.utc).isoformat())
    if result.returncode != 0:
        raise CodegenError(
            f"Building the generated C++ package failed ({toolchain.name}, exit "
            f"{result.returncode}).\nCommand: {' '.join(command)}\n"
            f"{result.stderr.strip()}"
        )
    if not output_path.is_file():
        raise CodegenError(
            f"The C++ package build reported success but produced no "
            f"{output_path}."
        )
    return output_path


def build_hexagon_program_library(sources, output: str | Path, *, target: str, defines=(), extra_objects=()) -> Path:
    """Link several generated sources of one Hexagon ``target`` into one DSP library.

    Program i keeps its kernels and its entry renamed to ``<symbol>__program<i>``;
    a generated dispatcher is the library's ``hexagon_forward_buffers``. The
    programs share the library's Hexagon runtime state (one weight-layout
    ownership table, worker pool and HMX lease), so they may run on one rdata
    buffer: a decode and a prefill program of the same layers.

    ``defines``: extra preprocessor names for every program (e.g. the op
    library's FTT_HEXAGON_OPLIB_STAGE_WEIGHTS); ``extra_objects``: more objects
    linked into the library (the op library's expf); none by default."""

    toolchain = resolve_toolchain(target)
    sources = [Path(source).resolve() for source in sources]
    output = Path(output).resolve()
    if len(sources) < 2:
        raise CodegenError("A multi-program library needs at least two programs.")
    work = output.parent / (output.name + ".objects")
    work.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if not source.is_file():
            raise CodegenError(f"Generated C++ source {source} is missing.")
    # Libraries of this many programs pass the 8 MiB reach of a direct call; skip the attempt without long calls.
    use_long_calls = os.environ.get("FLAGMEGA_HEXAGON_LONG_CALLS") == "1" or len(sources) >= 12
    if use_long_calls:
        return _link_hexagon_programs(toolchain, sources, output, work, ("-mlong-calls",), ("-Wl,-Bsymbolic",),
                                      defines=defines, extra_objects=extra_objects)
    try:
        return _link_hexagon_programs(toolchain, sources, output, work, (), defines=defines,
                                      extra_objects=extra_objects)
    except CodegenError as error:
        # Past +-8 MiB of text (mixed K-quant weights: two forms of each layer per program) a
        # direct call cannot reach every function: rebuild with constant-extended calls, and bind
        # the library's own symbols locally (the prebuilt HexKL code otherwise calls through PLT
        # entries at the start of the image). R_HEX_B22_PCREL / R_HEX_PLT_B22_PCREL.
        if "Relocation overflow" not in str(error) or "B22_PCREL" not in str(error):
            raise
    return _link_hexagon_programs(toolchain, sources, output, work, ("-mlong-calls",), ("-Wl,-Bsymbolic",),
                                  defines=defines, extra_objects=extra_objects)


def _link_hexagon_programs(toolchain, sources, output, work, extra_flags, extra_link_flags=(), defines=(),
                           extra_objects=()) -> Path:
    from concurrent.futures import ThreadPoolExecutor

    from flagmega.compiler.core.codegen.cpp.build_support.toolchain import cpp_include_flags
    from flagmega.compiler.core.codegen.cpp.platforms.hexagon.dispatch_source import (
        _HEXAGON_MAP_CALLS,
        _HEXAGON_MAP_WINDOW,
        _HEXAGON_PROGRAM_SYMBOLS,
    )
    include_flags = cpp_include_flags()
    objects, declarations, cases, commands = [], [], [], []
    for index, source in enumerate(sources):
        obj = work / f"program{index}.o"
        renames = tuple(f"-D{symbol}={symbol}__program{index}" for symbol in _HEXAGON_PROGRAM_SYMBOLS)
        command = (str(toolchain.compiler), *toolchain.target_flags, *extra_flags, "-std=c++20", "-O3",
                   *toolchain.host_flags, *renames, *(f"-D{name}" for name in defines), f"-D{toolchain.arch_define}",
                   *include_flags, "-c",
                   str(source), "-o", str(obj))
        commands.append(command)
        objects.append(str(obj))
        declarations.append(f"int hexagon_forward_buffers__program{index}(const unsigned char *, int, unsigned char *,"
                            f" int, unsigned long long *);")
        cases.append(
            f"    case {index}: rc = hexagon_forward_buffers__program{index}(in, in_len, out, out_len, us); break;"
        )
    dispatch = work / "dispatch.cpp"
    reports = ["ftt_hexagon_chunk_done(" in source.read_text(encoding="utf-8") for source in sources]
    window = {name: text if any(reports) else "" for name, text in _HEXAGON_MAP_WINDOW.items()}
    report_flags = ", ".join("true" if r else "false" for r in reports)
    window["window_include"] = window["window_include"].replace("@", report_flags)
    if any(reports):
        extra_link_flags = (*extra_link_flags, *(f"-Wl,--wrap={name}" for name in _HEXAGON_MAP_CALLS))
    dispatch_src = _HEXAGON_DISPATCH.format(
        declarations="\n".join(declarations), cases="\n".join(cases), **window
    )
    dispatch.write_text(dispatch_src)
    dispatch_object = work / "dispatch.o"
    commands.append((str(toolchain.compiler), *toolchain.target_flags, *extra_flags, "-std=c++20", "-O2",
                     *toolchain.host_flags, *include_flags, "-c", str(dispatch), "-o", str(dispatch_object)))
    max_jobs = int(os.environ.get("FLAGMEGA_HEXAGON_BUILD_JOBS", str(min(os.cpu_count() or 4, 10))))
    with ThreadPoolExecutor(max_workers=max(1, min(len(commands), max_jobs))) as pool:
        for future in [pool.submit(_run_build, cmd, toolchain) for cmd in commands]:
            future.result()
    _run_build(
        (str(toolchain.compiler), *toolchain.target_flags, *toolchain.host_flags, "-shared",
         str(dispatch_object), *objects, *map(str, extra_objects), "-o", str(output),
         *toolchain.link_flags, *extra_link_flags),
        toolchain,
    )
    return output


def _run_build(command, toolchain) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise CodegenError(f"Building the Hexagon program library failed ({toolchain.name}, exit "
                           f"{result.returncode}).\nCommand: {' '.join(command)}\n{result.stderr.strip()}")


def toolchain_available(target: str) -> bool:

    if target == ESP32P4_TARGET:
        from flagmega.compiler.core.codegen.cpp.platforms.espressif.esp32p4.build import toolchain_paths

        return all(path.is_file() for path in toolchain_paths())
    factory = _TOOLCHAINS.get(str(target))
    if factory is None:
        return False
    compiler = factory().compiler
    return compiler.is_file()


from flagmega.compiler.core.codegen.cpp.build_support.cpu_toolchain import (
    CPU_GENERIC_ARCH_FLAG as CPU_GENERIC_ARCH_FLAG,
)
from flagmega.compiler.core.codegen.cpp.build_support.cpu_toolchain import (
    CPU_SVE_ARCH_FLAG as CPU_SVE_ARCH_FLAG,
)
from flagmega.compiler.core.codegen.cpp.build_support.cpu_toolchain import (
    cpu_aarch64_toolchain as cpu_aarch64_toolchain,
)
from flagmega.compiler.core.codegen.cpp.build_support.cpu_toolchain import (
    cpu_compiler_family as cpu_compiler_family,
)
from flagmega.compiler.core.codegen.cpp.build_support.cpu_toolchain import (
    cpu_execution_contract as cpu_execution_contract,
)
from flagmega.compiler.core.codegen.cpp.build_support.cpu_toolchain import (
    validate_cpu_dot_model as validate_cpu_dot_model,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    ESP32P4_TARGET as ESP32P4_TARGET,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    FLAGMEGA_ABI_INCLUDE_DIR as FLAGMEGA_ABI_INCLUDE_DIR,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    FTT_INCLUDE_DIR as FTT_INCLUDE_DIR,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    FTT_ROOT as FTT_ROOT,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    HexagonBuildDefaults as HexagonBuildDefaults,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    amd_toolchain as amd_toolchain,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    cpp_include_dirs as cpp_include_dirs,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    cpp_include_flags as cpp_include_flags,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    hexagon_toolchain as hexagon_toolchain,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    iluvatar_bi_v150_toolchain as iluvatar_bi_v150_toolchain,
)
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import (
    nvidia_toolchain as nvidia_toolchain,
)

_TOOLCHAINS = {
    "iluvatar-bi-v150": iluvatar_bi_v150_toolchain,
    "cpu-aarch64": cpu_aarch64_toolchain,
}

for _target in ("amd-gfx1151",):
    _TOOLCHAINS[_target] = lambda target=_target: amd_toolchain(target)

for _target in ("nvidia-sm89", "nvidia-sm90", "nvidia-sm120"):
    _TOOLCHAINS[_target] = lambda target=_target: nvidia_toolchain(target)

for _arch in _HEXAGON_BUILD_DEFAULTS:
    _TOOLCHAINS[f"hexagon-{_arch}"] = lambda target=f"hexagon-{_arch}": hexagon_toolchain(target)


__all__ = [
    "CppToolchain",
    "CPU_BF16_DOTS",
    "CPU_COMPILER_FAMILIES",
    "CPU_DOT_MODELS",
    "CPU_GENERIC_ARCH_FLAG",
    "CPU_GENERIC_DOTS",
    "CPU_HARDWARE_DOT",
    "CPU_NEON_LANE_DOT",
    "CPU_NEON_RNO_DOT",
    "CPU_NUMERICS_FLAGS",
    "CPU_REFERENCE_DOT",
    "CPU_SCALAR_RNO_DOT",
    "CPU_SVE_ARCH_FLAG",
    "CPU_SVE_DOTS",
    "CPU_SVE_LANE_DOT",
    "CPU_SVE_RNO_DOT",
    "FLAGMEGA_ABI_INCLUDE_DIR",
    "FTT_INCLUDE_DIR",
    "FTT_ROOT",
    "build_cpp_package",
    "cpu_compiler_family",
    "cpu_execution_contract",
    "cpp_include_dirs",
    "cpp_include_flags",
    "resolve_toolchain",
    "toolchain_available",
    "validate_cpp_max_registers",
]
