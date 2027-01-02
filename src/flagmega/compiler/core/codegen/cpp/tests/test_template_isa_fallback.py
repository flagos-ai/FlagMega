# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for declarative ISA-family fallback in CppTemplateRegistry."""

from __future__ import annotations

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.codegen.cpp import renderer
from flagmega.compiler.core.codegen.cpp.templates import (
    CppKernelTemplateSpec,
    CppTemplateRegistry,
)
from flagmega.compiler.core.codegen.triton.families.selection.loader import _is_excluded
from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.core.targets.hardware_model import load_hardware_model
from flagmega.contracts.hardware_model import CatalogConfig
from flagmega.errors import CodegenError


def test_cpp_template_registry_isa_fallback_order(tmp_path):
    registry = CppTemplateRegistry(root=tmp_path)
    spec = CppKernelTemplateSpec(
        kernel="rms_norm",
        variant="portable",
        platform="canaan",
        architecture="k230",
        isa_family="riscv64",
        isa_profile="rvv",
    )
    candidates = registry.candidates(spec)
    # Must search vendor/arch -> vendor -> isa_family/isa_profile -> isa_family -> portable.
    prefix_order = [
        "kernels/norm/rms_norm/platforms/canaan/k230/portable.cpp.jinja",
        "kernels/norm/rms_norm/platforms/canaan/portable.cpp.jinja",
        "kernels/norm/rms_norm/platforms/riscv64/rvv/portable.cpp.jinja",
        "kernels/norm/rms_norm/platforms/riscv64/portable.cpp.jinja",
        "kernels/norm/rms_norm/portable.cpp.jinja",
    ]
    indices = [candidates.index(item) for item in prefix_order]
    assert indices == sorted(indices)

    # Create only the shared riscv64/rvv template and portable fallback; riscv64/rvv wins.
    portable = tmp_path / "kernels/norm/rms_norm/portable.cpp.jinja"
    portable.parent.mkdir(parents=True, exist_ok=True)
    portable.write_text("// portable\n", encoding="utf-8")
    rvv = tmp_path / "kernels/norm/rms_norm/platforms/riscv64/rvv/portable.cpp.jinja"
    rvv.parent.mkdir(parents=True, exist_ok=True)
    rvv.write_text("// shared rvv\n", encoding="utf-8")
    assert registry.resolve(spec) == "kernels/norm/rms_norm/platforms/riscv64/rvv/portable.cpp.jinja"

    # A more specific vendor/arch template overrides the shared ISA fallback.
    k230 = tmp_path / "kernels/norm/rms_norm/platforms/canaan/k230/portable.cpp.jinja"
    k230.parent.mkdir(parents=True, exist_ok=True)
    k230.write_text("// k230\n", encoding="utf-8")
    assert registry.resolve(spec) == "kernels/norm/rms_norm/platforms/canaan/k230/portable.cpp.jinja"


def test_cpp_template_spec_rejects_isa_profile_without_family():
    with pytest.raises(CodegenError, match="isa_family"):
        CppKernelTemplateSpec(kernel="rms_norm", variant="portable", isa_profile="rvv")


def test_selection_loader_uses_hardware_isa_fallback(tmp_path):
    custom_registry = CppTemplateRegistry(root=tmp_path)
    rvv_only = tmp_path / "kernels/norm/rms_norm/platforms/riscv64/rvv/isa_only.cpp.jinja"
    rvv_only.parent.mkdir(parents=True, exist_ok=True)
    rvv_only.write_text("// isa-only template\n", encoding="utf-8")

    def available(family, variant, platform, architecture, *, isa_family=None, isa_profile=None):
        return custom_registry.available(
            CppKernelTemplateSpec(
                family, variant, platform, architecture,
                isa_family=isa_family, isa_profile=isa_profile,
            )
        )

    impl = TritonImplementation(
        id="tir.rms_norm.isa_only",
        family="rms_norm",
        variant="isa_only",
    )
    cfg = CatalogConfig(filter_by_cpp_template=True)
    rvv_hw = load_hardware_model("spacemit-k3")
    assert rvv_hw.isa_family == "riscv64" and rvv_hw.isa_profile == "rvv"
    assert not _is_excluded(impl, cfg, rvv_hw, None, available, None)

    no_isa_hw = replace(rvv_hw, isa_family=None, isa_profile=None)
    assert _is_excluded(impl, cfg, no_isa_hw, None, available, None)


def test_describe_cpp_package_resolves_isa_only_template(tmp_path, monkeypatch):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("float32", (4,))
            lhs = self.input("lhs", kind, id="lhs")
            rhs = self.input("rhs", kind, id="rhs")
            output = fm.F.math.add(lhs, rhs, name="output")
            self.function("main", (lhs, rhs), (output,))

    module = Graph().build()

    compiled = Compiler(
        CompileOptions(target="cpu-aarch64", codegen_backend="cpp", execution_policy="emulated-grid/v1")
    ).compile(module).module
    baseline = renderer.describe_cpp_package(compiled)
    raw_specs = baseline["kernel_template_specs"]
    assert raw_specs
    from flagmega.compiler.core.codegen.categories import KERNEL_FAMILY_CATEGORIES

    expected_templates = []
    for spec in raw_specs:
        kernel = str(spec["kernel"])
        variant = str(spec["variant"])
        category = KERNEL_FAMILY_CATEGORIES[kernel]
        rel = f"kernels/{category}/{kernel}/platforms/riscv64/rvv/{variant}.cpp.jinja"
        isa_template = tmp_path / rel
        isa_template.parent.mkdir(parents=True, exist_ok=True)
        isa_template.write_text("// shared riscv64 rvv template\n", encoding="utf-8")
        expected_templates.append(rel)

    monkeypatch.setattr(renderer, "CppTemplateRegistry", lambda: CppTemplateRegistry(root=tmp_path))

    base_snapshot = dict(compiled.metadata["target_capability"])
    base_snapshot.pop("isa_family", None)
    base_snapshot.pop("isa_profile", None)
    with pytest.raises(CodegenError, match="no template"):
        renderer.describe_cpp_package(compiled, capability_snapshot=base_snapshot)

    rvv_snapshot = {**base_snapshot, "isa_family": "riscv64", "isa_profile": "rvv"}
    descriptor = renderer.describe_cpp_package(compiled, capability_snapshot=rvv_snapshot)
    assert descriptor["kernel_templates"] == tuple(expected_templates)


def test_profile_only_snapshot_does_not_mask_cpu_policy_or_worker_errors():
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("float32", (4,))
            lhs = self.input("lhs", kind, id="lhs")
            rhs = self.input("rhs", kind, id="rhs")
            output = fm.F.math.add(lhs, rhs, name="output")
            self.function("main", (lhs, rhs), (output,))

    compiled = Compiler(
        CompileOptions(target="cpu-aarch64", codegen_backend="cpp", execution_policy="emulated-grid/v1")
    ).compile(Graph().build()).module
    profile_only = {**dict(compiled.metadata["target_capability"]), "isa_profile": "rvv"}
    profile_only.pop("isa_family", None)

    bad_policy = replace(compiled, metadata={**compiled.metadata, "execution_policy": "invalid/v1"})
    with pytest.raises(CodegenError, match="Unsupported CPU execution policy"):
        renderer.describe_cpp_package(bad_policy, capability_snapshot=profile_only)

    worker_mod = replace(compiled, metadata={**compiled.metadata, "execution_policy": "cpu-worker/v1"})
    with pytest.raises(CodegenError, match="worker"):
        renderer.describe_cpp_package(worker_mod, capability_snapshot=profile_only)
