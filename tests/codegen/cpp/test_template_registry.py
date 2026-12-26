# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.cpp.templates import CppKernelTemplateSpec, CppTemplateRegistry


def test_custom_root_orders_candidates_by_specialization_before_layout(tmp_path):
    registry = CppTemplateRegistry(tmp_path)
    spec = CppKernelTemplateSpec("embedding", "decode", "nvidia", "sm90")
    cat_arch = "kernels/embedding/embedding/platforms/nvidia/sm90/decode.cpp.jinja"
    flat_arch = "kernels/embedding/platforms/nvidia/sm90/decode.cpp.jinja"
    cat_platform = "kernels/embedding/embedding/platforms/nvidia/decode.cpp.jinja"
    flat_platform = "kernels/embedding/platforms/nvidia/decode.cpp.jinja"
    cat_generic = "kernels/embedding/embedding/decode.cpp.jinja"
    flat_generic = "kernels/embedding/decode.cpp.jinja"

    for relative in (cat_generic, flat_arch):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert registry.resolve(spec) == flat_arch

    (tmp_path / flat_arch).unlink()
    (tmp_path / cat_generic).unlink()
    for relative in (flat_generic, cat_platform):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert registry.resolve(spec) == cat_platform
    assert registry.candidates(spec) == (
        cat_arch, flat_arch, cat_platform, flat_platform, cat_generic, flat_generic,
    )


def test_render_merged_tensor_transform_variants(tmp_path):
    import shutil
    import subprocess

    import pytest

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ unavailable")
    registry = CppTemplateRegistry()
    args = {
        "source": {"type": "float", "pointer": True},
        "result": {"type": "float", "pointer": True},
    }
    source = ["#include <ftt/ftt.h>"]
    for family, symbol, platform in (("pad", "pad_rows", "cpu"), ("slice", "slice_rows", "cpu_worker")):
        template = registry.resolve(CppKernelTemplateSpec(family, "local", platform))
        context = {
            "platform": "cpu", "distributed_entry": False, "block_threads": 1, "argument_types": args,
            "mesh_hierarchy": (1,),
            "render_calls": [{
                "family": family, "variant": "local", "symbol": symbol, "arguments": list(args),
                "capacity": 5, "active": "offsets < 4", "input_active": "(offsets >= 1) & (offsets < 3)",
                "pad_value": 9, "source": "source", "result": "result",
                "source_offset": "offsets - 1", "result_offset": "offsets",
            }],
        }
        source.append(registry.render(template, context))
    source.append("""
int main() {
    float input[] = {2, 3}, padded[5]{}, sliced[5]{};
    pad_rows(input, padded);
    slice_rows(input, sliced);
    const float expected[] = {9, 2, 3, 9, 0};
    for (int i = 0; i < 5; ++i) {
        if (padded[i] != expected[i] || sliced[i] != expected[i]) return 1;
    }
    return 0;
}
""")
    cpp = tmp_path / "tensor_transform.cc"
    exe = tmp_path / "tensor_transform"
    cpp.write_text("\n".join(source))
    subprocess.run([compiler, "-std=c++20", "-DFTT_ARCH_CPU", "-fno-exceptions", "-fno-rtti",
                    "-Wall", "-Wextra", "-Werror", "-I", str(FTT_INCLUDE_DIR), str(cpp), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_builtin_template_budget():
    root = CppTemplateRegistry().root
    templates = sorted(root.rglob("*.jinja"))

    assert len(templates) <= 45
    assert all(path.name.endswith(".cpp.jinja") for path in templates)
    assert all(len(path.read_text().splitlines()) <= 250 for path in templates)
