# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical placement guidance for source changes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from flagmega.compiler.core.codegen.categories import OP_CATEGORY_SET
from flagmega.lint.core.sources import SOURCE_DIRECTORY
from flagmega.lint.core.vocab import ALLOWED_VENDORS, QUANTIZATION_FORMATS, TRANSFORM_VERBS
from flagmega.lint.rules.arch.layers import (
    ALLOWED_DEPENDENCIES,
    RUNTIME_ARTIFACT_MODULES,
    classify_module,
    rule_violation,
)

_GATES = ("flagmega lint --json", "python scripts/generate_op_stubs.py --check")
_TRITON = "compiler/core/codegen/triton"
_PLATFORM = {"dialect-op", "target", "target-pass", "renderer", "microkernel", "jit-kernel", "candidate", "catalog",
             "template", "cuda-asset", "runtime-kernel", "hal"}
_CATEGORY = {
    "op", "evaluator", "pass", "renderer", "microkernel", "jit-kernel", "cpp-kernel",
    "candidate", "catalog", "template",
}
_DTYPE = {"dialect-op", "renderer", "microkernel", "jit-kernel", "candidate", "catalog", "template", "runtime-kernel"}
_PROBES = (
    "io", "errors", "ir", "contracts", "compiler.core.rewrite.pattern_match", "abi",
    "compiler.core.evaluator", "compiler.core.rewrite", "compiler.core.rewrite.egraph",
    "compiler.core.diagnostics", "compiler.core.passes", "compiler.core.importer",
    "compiler.ops", "compiler.models", "compiler.targets",
    "compiler.core.codegen", "compiler.core.codegen.triton", "compiler.core.codegen.cpp",
    "artifacts", "artifacts.core", "runtime", "hosting", "query",
)


@dataclass(frozen=True)
class _Placement:
    directory: str
    filename: str
    tests: str


_ROLES = {
    "op": _Placement("ir/ops/nn/{category}", "<name>.py", "src/flagmega/ir/ops/tests"),
    "dialect-op": _Placement("compiler/core/dialects/{dialect}/ops", "<name>.py", "src/flagmega/ir/ops/tests"),
    "evaluator": _Placement("compiler/ops/{category}", "evaluate.py", "src/flagmega/compiler/core/evaluator/tests"),
    "rule": _Placement("compiler/ops/fused", "<verb>_<name>.py", "src/flagmega/compiler/core/rewrite/algebraic/tests"),
    "pass": _Placement("compiler/core/passes/{category}", "<verb>_<name>.py", "src/flagmega/compiler/core/passes"),
    "target": _Placement("compiler/targets/{platform}", "target.py", "src/flagmega/compiler/core/targets/tests"),
    "target-pass": _Placement(
        "compiler/targets/{platform}/passes", "<verb>_<name>.py", "src/flagmega/compiler/core/targets/tests",
    ),
    "renderer": _Placement("compiler/ops/{category}/codegen/triton/bindings{variant}", "<name>.py",
                           "src/flagmega/compiler/core/codegen/triton/tests"),
    "microkernel": _Placement("compiler/ops/{category}/codegen/triton/templates/{family}{platforms}",
                              "<variant>.py.jinja", "src/flagmega/compiler/core/codegen/triton/tests"),
    "jit-kernel": _Placement("compiler/ops/{category}/codegen/triton/kernels/{jit_target}",
                             "<name>.py", "src/flagmega/compiler/core/codegen/triton/tests"),
    "cpp-kernel": _Placement("compiler/ops/{category}/codegen/cpp/include/ftt/ops/{category}",
                             "<name>.h", "src/flagmega/compiler/core/codegen/cpp/tests"),
    "candidate": _Placement("compiler/ops/{category}/codegen/triton{variant}", "select.py",
                            "src/flagmega/compiler/core/codegen/triton/tests"),
    "catalog": _Placement(
        "compiler/ops/{category}/codegen/platforms/{vendor}", "{arch}.toml",
        "src/flagmega/compiler/core/codegen/triton/tests",
    ),
    "template": _Placement("compiler/ops/{category}/codegen/triton/templates/{family}{platforms}",
                           "<variant>.py.jinja", "src/flagmega/compiler/core/codegen/triton/tests"),
    "cuda-asset": _Placement(
        f"{_TRITON}/assets/cuda/{{platform}}", "<name>.cu (or .cuh)",
        "src/flagmega/compiler/core/codegen/triton/tests",
    ),
    "runtime-kernel": _Placement("runtime/backends/triton/kernels/{runtime_platform}{format_dir}",
                                 "<name>.py", "src/flagmega/runtime"),
    "hal": _Placement("runtime/hal/{vendor}", "hal.py", "src/flagmega/runtime/hal"),
    "importer": _Placement("compiler/models/<model>", "importer.py", "src/flagmega/compiler/core/importer/tests"),
    "test": _Placement("src/flagmega/<subsystem>/<module>/tests", "test_<name>.py", "src/flagmega"),
}
_PLATFORM_CATALOG = _Placement(
    "compiler/targets/{vendor}", "{arch}.toml", "src/flagmega/compiler/core/codegen/triton/tests",
)


def _platform(value: str | None) -> tuple[str, str]:
    if value is None:
        return "<vendor>", "<arch>"
    vendor, _, architecture = value.partition("/")
    if vendor not in ALLOWED_VENDORS:
        raise ValueError(f"Unknown platform vendor {vendor!r}; choose from {', '.join(sorted(ALLOWED_VENDORS))}.")
    choices = sorted(ALLOWED_VENDORS[vendor])
    if architecture not in choices:
        platforms = ", ".join(f"{vendor}/{arch}" for arch in choices)
        raise ValueError(f"Invalid platform {value!r}; choose from {platforms}.")
    return vendor, architecture


def _validate_option(label: str, value: str | None, choices, roles: set[str], role: str) -> None:
    if value is None:
        return
    if choices and value not in choices:
        raise ValueError(f"Unknown {label} {value!r}; choose from {', '.join(sorted(choices))}.")
    if role not in roles:
        raise ValueError(f"Role {role!r} does not use {label}; choose from {', '.join(sorted(roles))}.")


def _placement_values(role: str, platform: str | None, category: str | None, dtype: str | None) -> dict[str, str]:
    vendor, arch = _platform(platform)
    if role == "cuda-asset":
        if platform and vendor != "nvidia":
            raise ValueError("Role 'cuda-asset' requires an nvidia/<arch> platform.")
        vendor = "nvidia"
    platforms = f"/platforms/{platform}" if platform else ""
    format_dir = f"/{dtype}" if dtype else ""
    dialect = f"hardware/{platform}" if platform else f"quantized/{dtype}" if dtype else "<dialect>"
    variant = platforms or (format_dir if role == "renderer" else "")
    return {
        "vendor": vendor, "arch": arch, "platform": f"{vendor}/{arch}", "platforms": platforms,
        "jit_target": f"platforms/{platform}" if platform else "portable",
        "variant": variant, "runtime_platform": platform or "portable",
        "format_dir": format_dir, "category": category or ("matmul" if dtype else "<category>"),
        "dialect": dialect, "family": "<family>",
    }


def _import_guidance(directory: str) -> tuple[str, list[str], list[str]]:
    module = "flagmega." + ".".join(Path(directory).parts)
    layer, domain = classify_module(module)
    if layer in ALLOWED_DEPENDENCIES and domain != "abi":
        return layer, sorted(ALLOWED_DEPENDENCIES[layer]), []
    candidates = (*_PROBES, *(f"artifacts.{name}" for name in RUNTIME_ARTIFACT_MODULES))
    allowed = {name for name in candidates if rule_violation(module, f"flagmega.{name}") is None}
    probes = {classify_module(f"flagmega.{name}")[0] for name in allowed}
    if rule_violation(module, module) is None:
        probes.add(layer)
    return layer, sorted(probes), sorted(allowed) if layer == "L5" else []


def query_where(role: str, platform: str | None = None, category: str | None = None,
                dtype: str | None = None) -> dict:
    """Return taxonomy placement and layer guidance for an implementation role."""
    if role not in _ROLES:
        raise ValueError(f"Unknown role {role!r}; choose from {', '.join(sorted(_ROLES))}.")
    _validate_option("platform", platform, None, _PLATFORM, role)
    _validate_option("category", category, OP_CATEGORY_SET, _CATEGORY, role)
    _validate_option("dtype", dtype, QUANTIZATION_FORMATS, _DTYPE, role)
    if role == "dialect-op" and platform and dtype:
        raise ValueError("Choose either a hardware platform or a quantized dialect format for a dialect op.")
    placement = _ROLES[role]
    if role == "catalog" and platform and category is None and dtype is None:
        placement = _PLATFORM_CATALOG
    values = _placement_values(role, platform, category, dtype)
    directory = placement.directory.format_map(values)
    filename = placement.filename.format_map(values)
    if dtype and (role == "microkernel" or (role == "renderer" and platform)):
        filename = f"{dtype}_{filename}"
    layer, imports, domains = (None, [], []) if role == "test" else _import_guidance(directory)
    return {
        "role": role, "directory": directory if role == "test" else (SOURCE_DIRECTORY / directory).as_posix(),
        "filename": filename, "layer": layer, "allowed_import_layers": imports,
        **({"allowed_import_domains": domains} if domains else {}),
        "platform": platform, "category": category, "dtype": dtype,
        "transform_verbs": sorted(TRANSFORM_VERBS) if "<verb>" in filename else [],
        "verify_commands": [f"python -m pytest {placement.tests} -q", *_GATES],
    }
