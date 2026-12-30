# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Toolchain."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from flagmega.compiler.core.codegen.backend_options import validate_cpp_max_registers as validate_cpp_max_registers
from flagmega.errors import CodegenError


def _resolve_ftt_root() -> Path:
    """Resolve the FTT C++ library root for both checkout and installed-wheel layouts."""
    flagmega_root = Path(__file__).resolve().parents[5]
    bundled = flagmega_root / "_ftt"
    if (bundled / "include" / "ftt" / "ftt.h").is_file():
        return bundled
    return flagmega_root.parent / "ftt"


FTT_ROOT = _resolve_ftt_root()
FTT_INCLUDE_DIR = FTT_ROOT / "include"
FLAGMEGA_ABI_INCLUDE_DIR = Path(__file__).resolve().parents[5] / "abi" / "native" / "include"
ESP32P4_TARGET = "espressif-esp32p4"


def cpp_include_dirs() -> tuple[Path, ...]:
    """Return core FTT, FlagMega native ABI, and per-op C++ header include roots in deterministic order."""
    from flagmega.compiler.ops import iter_op_cpp_include_dirs

    return (FTT_INCLUDE_DIR, FLAGMEGA_ABI_INCLUDE_DIR, *iter_op_cpp_include_dirs())


def cpp_include_flags() -> tuple[str, ...]:
    """Return ``-I<dir>`` flags for core FTT and every op C++ header include root."""
    return tuple(f"-I{directory}" for directory in cpp_include_dirs())


@dataclass(frozen=True)
class CppToolchain:
    """One backend's device-C++ compiler invocation."""

    name: str
    compiler: Path
    # Flags that select the device target. Separate from the generic flags so
    # a second architecture only supplies these.
    target_flags: tuple[str, ...]
    link_flags: tuple[str, ...]
    # Preprocessor definition that selects the FTT arch headers.
    arch_define: str
    host_flags: tuple[str, ...] = ("-fPIC",)

    def command(
        self, source: Path, output: Path, *, max_registers_per_thread: int | None = None,
    ) -> tuple[str, ...]:
        validate_cpp_max_registers(max_registers_per_thread, target=self.name)
        if max_registers_per_thread is not None and self.arch_define == "FTT_ARCH_AMD":
            raise CodegenError("AMD hipcc C++ toolchain does not accept NVCC --maxrregcount.")
        resource_flags = (() if max_registers_per_thread is None else
                          (f"--maxrregcount={max_registers_per_thread}",))
        return (
            str(self.compiler),
            *self.target_flags,
            "-std=c++20",
            "-O3",
            *resource_flags,
            *self.host_flags,
            "-shared",
            f"-D{self.arch_define}",
            *cpp_include_flags(),
            str(source),
            "-o",
            str(output),
            *self.link_flags,
        )


def _corex_root() -> Path:
    """Resolve the COREX installation the device compiler lives in."""

    override = os.environ.get("COREX_HOME")
    if override:
        return Path(override)
    return Path("/usr/local/corex")


def iluvatar_bi_v150_toolchain() -> CppToolchain:
    root = _corex_root()
    return CppToolchain(
        name="iluvatar-bi-v150",
        compiler=root / "bin" / "clang++",
        # `-x ivcore` selects COREX's device-C++ driver mode; ivcore11 is the
        # BI-V150's device architecture. Extra load latency lets the vendor
        # scheduler move packed BF16 loads ahead of dependent dot instructions,
        # including its pass after register allocation. Measured together on
        # the full decode package; neither flag changes arithmetic ordering.
        target_flags=("-x", "ivcore", "--cuda-gpu-arch=ivcore11",
                      "-mllvm", "-iluvatar-extra-load-latency=80",
                      "-mllvm", "-iluvatar-extra-latency-post-ra=40"),
        link_flags=(f"-L{root / 'lib64'}", "-lcudart"),
        arch_define="FTT_ARCH_ILUVATAR",
    )


@dataclass(frozen=True)
class HexagonBuildDefaults:
    """Kernel configuration of one cDSP architecture. Each field has an environment override."""

    # The in-tree HMX instructions instead of the HexKL add-on (FLAGMEGA_HEXAGON_NATIVE_HMX).
    native_hmx: bool = False
    # INT8 matrix-unit projections (FLAGMEGA_HEXAGON_W8A8_HMX).
    w8a8_hmx: bool = False
    # HVX worker count; None keeps the header's default (FLAGMEGA_HEXAGON_POOL_PARTS).
    pool_parts: int | None = None


_HEXAGON_BUILD_DEFAULTS = {
    "v73": HexagonBuildDefaults(),
    "v81": HexagonBuildDefaults(native_hmx=True, w8a8_hmx=True, pool_parts=8),
}


def _hexagon_flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0") == "1"


def hexagon_toolchain(target: str) -> CppToolchain:
    """Qualcomm Hexagon SDK clang (HEXAGON_TOOLS_ROOT = .../HEXAGON_Tools/<version>/Tools)."""

    arch = str(target).removeprefix("hexagon-")
    if arch not in _HEXAGON_BUILD_DEFAULTS:
        raise CodegenError(f"Unknown Hexagon target {target!r}; known: "
                           f"{sorted('hexagon-' + name for name in _HEXAGON_BUILD_DEFAULTS)}.")
    if os.environ.get("FLAGMEGA_HEXAGON_ARCH", arch) != arch:
        raise CodegenError(f"FLAGMEGA_HEXAGON_ARCH={os.environ['FLAGMEGA_HEXAGON_ARCH']} no longer selects the "
                           f"architecture: compile for the target hexagon-{os.environ['FLAGMEGA_HEXAGON_ARCH']}.")
    defaults = _HEXAGON_BUILD_DEFAULTS[arch]
    root = Path(os.environ.get("HEXAGON_TOOLS_ROOT", "/opt/hexagon/Tools"))
    compiler_name = "hexagon-clang++.exe" if os.name == "nt" else "hexagon-clang++"
    compiler = root / "bin" / compiler_name
    if not compiler.is_file():
        compiler = root / "bin" / "hexagon-clang++"
    target_flags = (f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-mhvx-ieee-fp", "-G0")
    link_flags: tuple[str, ...] = ()
    sdk = os.environ.get("HEXAGON_SDK_ROOT")
    if sdk:
        # A DSP-loadable library for the FastRPC runtime: the SDK's HAP headers,
        # no host start files, and the target's PIC libc/libgcc (as SDK skels).
        pic = root / "target" / "hexagon" / "lib" / arch / "G0" / "pic"
        target_flags += ("-DFTT_HEXAGON_FASTRPC", f"-I{Path(sdk) / 'incs'}", f"-I{Path(sdk) / 'incs' / 'stddef'}",
                         f"-I{Path(sdk) / 'rtos' / 'qurt' / f'compute{arch}' / 'include' / 'qurt'}",
                         "-fno-exceptions", "-fno-rtti")
        if os.name == "nt":
            # Avoid embedding Windows host paths in DT_NEEDED; the DSP shell provides libc/libm.
            link_flags = ("-nostdlib", str(pic / "libgcc.a"))
        else:
            link_flags = ("-nostdlib", str(pic / "libgcc.a"), "-Wl,--no-as-needed", str(pic / "libc.so"))
        hexkl = os.environ.get("HEXKL_ROOT")
        if hexkl:
            # HMX (prefill) kernels through the QTI HexKL micro API: headers and
            # the static library of the add-on, located by HEXKL_ROOT (not part
            # of this tree). Without it the fp16_hmx calls take their scalar path.
            target_flags += ("-mhmx", "-Drestrict=__restrict", f"-I{Path(hexkl) / 'include'}")
            link_flags = (str(Path(hexkl) / "lib" / f"hexagon_toolv19_{arch}" / "libhexkl_micro.a"), *link_flags)
        elif _hexagon_flag("FLAGMEGA_HEXAGON_NATIVE_HMX", defaults.native_hmx):
            target_flags += ("-mhmx", "-DFTT_HEXAGON_NATIVE_HMX=1", "-Drestrict=__restrict")
        pool_parts = os.environ.get("FLAGMEGA_HEXAGON_POOL_PARTS") or defaults.pool_parts
        if pool_parts:
            target_flags += (f"-DFTT_POOL_PARTS={int(pool_parts)}",)
        if _hexagon_flag("FLAGMEGA_HEXAGON_Q4K_VRMPY", False):
            target_flags += ("-DFTT_HEXAGON_Q4K_VRMPY=1",)
        if _hexagon_flag("FLAGMEGA_HEXAGON_W8A8_HMX", defaults.w8a8_hmx):
            target_flags += ("-DFTT_HEXAGON_W8A8_HMX=1",)
        elif defaults.w8a8_hmx:
            raise CodegenError(f"FLAGMEGA_HEXAGON_W8A8_HMX=0 is not supported on hexagon-{arch}: its prefill kernels "
                               "without INT8 activations return NaN.")
        if os.environ.get("FLAGMEGA_HEXAGON_KV_CELL_MAJOR") == "1":
            target_flags += ("-DFTT_KV_CELL_MAJOR=1", "-DFTT_HEXAGON_KV_TOKEN_MAJOR=1")
        elif os.environ.get("FLAGMEGA_HEXAGON_KV_TOKEN_MAJOR") == "1":
            target_flags += ("-DFTT_HEXAGON_KV_TOKEN_MAJOR=1",)
        if os.environ.get("FLAGMEGA_HEXAGON_KERNEL_PROFILE") == "1":
            target_flags += ("-DFTT_KERNEL_PROFILE=1",)
    return CppToolchain(
        name=f"hexagon-{arch}",
        compiler=compiler,
        target_flags=target_flags,
        link_flags=link_flags,
        arch_define="FTT_ARCH_HEXAGON",
    )





def nvidia_toolchain(target: str) -> CppToolchain:
    """NVCC's driver syntax differs from the COREX clang driver."""
    root = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda")
    compiler = root / "bin" / "nvcc"
    if not compiler.is_file() and not (os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")):
        found = shutil.which("nvcc")
        if found:
            compiler = Path(found)
    return CppToolchain(
        name=target,
        compiler=compiler,
        target_flags=("-x", "cu", f"-arch=sm_{target.removeprefix('nvidia-sm')}"),
        link_flags=(),  # NVCC supplies cudart and its installation's library path.
        arch_define="FTT_ARCH_NVIDIA",
        host_flags=("-Xcompiler", "-fPIC"),
    )


def amd_toolchain(target: str) -> CppToolchain:
    """hipcc from the active ROCm installation; workgroups stay in WGP mode."""
    root = Path(os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/rocm")
    override = os.environ.get("FLAGMEGA_HIPCC")
    return CppToolchain(
        name=target,
        compiler=Path(override) if override else root / "bin" / "hipcc",
        target_flags=("-x", "hip", f"--offload-arch={target.removeprefix('amd-')}"),
        link_flags=(),
        arch_define="FTT_ARCH_AMD",
    )
