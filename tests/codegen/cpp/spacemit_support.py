# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess

import pytest

from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR

def _compile(tmp_path, source, *, run=True, native_k3=False):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    path = tmp_path / "kernel.cc"
    path.write_text(source)
    command = [compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-O2",
               "-ffp-contract=off", "-pthread", "-I", str(FTT_INCLUDE_DIR), str(path)]
    if native_k3:
        from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.build import ISA

        command += [f"-march={ISA}", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT", "-lspert", "-ldl"]
    if run:
        binary = tmp_path / "kernel"
        subprocess.run([*command, "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True, timeout=120)
    else:
        subprocess.run([*command, "-fsyntax-only"], check=True)


def _edge(name, shape, offset, *, strides=None, physical=None):
    if strides is None:
        stride = 1
        strides = []
        for extent in reversed(shape):
            strides.insert(0, stride)
            stride *= extent if isinstance(extent, int) else 512
    return {
        "actual": name, "runtime_argument": "workspace", "runtime_value_kind": "pointer",
        "abi": {
            "active_shape_expressions": tuple(map(str, shape)),
            "scalar_storage_strides": strides, "scalar_lane_shape": (),
            "physical_buffer": physical or name, "pool_byte_offset": offset,
            "scalar_dtype": "float32", "scalar_itemsize": 4, "owner_count": 1, "storage": "workspace",
        },
    }


class _Graph:
    def __init__(self):
        self.count = 0
        self.calls = []
        self.absorbed = []
        self.tokens = "tokens"

    def tensor(self, *shape):
        self.count += 1
        return _edge(f"v{self.count}", shape, self.count * (1 << 26))

    def call(self, op, inputs, out, *, absorbed=True, **attrs):
        name = f"call_{len(self.calls)}"
        def params(edges):
            return [{"buffers": [edge]} for edge in edges]

        self.calls.append({"call": name, "semantic_op": op, "semantic_attrs": attrs,
                           "inputs": params(inputs), "outputs": params((out,))})
        if absorbed:
            self.absorbed.append(name)
        return out

    def slice(self, source, out, axis, start):
        return self.call("tensors.slice", (source,), out, axes=(axis,), starts=(start,), steps=(1,))

    def binding(self):
        return {
            "pools": [], "arguments": [], "signature": ["workspace"], "dim_bounds": {"tokens": (2, 512)},
            "call_abi": {"kernel_calls": self.calls,
                         "events": [{"kind": "kernel_call", "call": c["call"]} for c in self.calls]},
        }


def _silu(g):
    t = g.tokens
    x, weight = g.tensor(t, 512), g.tensor(t, 512)
    activated = g.call("math.silu", (x,), g.tensor(t, 512))
    g.call("math.mul", (activated, weight), g.tensor(t, 512), absorbed=False)
    return activated, weight
