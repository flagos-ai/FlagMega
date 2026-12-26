# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess

import pytest

from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
from flagmega.codegen.cpp.templates import CppTemplateRegistry


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_hexagon_generated_q8_projection_runs_with_scalar_policy(tmp_path, compiler):
    compiler = shutil.which(compiler)
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    body = CppTemplateRegistry().render(
        "kernels/quantized/block_fp8/platforms/hexagon/simt.cpp.jinja",
        {
            "render_calls": [{
                "symbol": "project", "family": "block_fp8", "variant": "simt",
                "arguments": ["input", "weights", "out"],
                "value": "input", "value_row": "input + 32 * native_m", "weight": "weights", "result": "out",
                "n_mask": "local_n_offsets != 1", "local_m": 2, "local_n_capacity": 3,
                "destination_offset": "3 * native_m + local_n_offsets",
                "weight_row_offset": "34 * local_n_offsets", "weight_encoding": "Q8_0",
                "activation_quantization": "fp16_hmx", "k": 32,
            }],
            "argument_types": {
                "input": {"type": "float", "pointer": True},
                "weights": {"type": "unsigned char", "pointer": True},
                "out": {"type": "float", "pointer": True},
            },
            "mesh_hierarchy": [1],
            "distributed_entry": False,
            "block_threads": 1,
            "platform": "hexagon",
        },
    )
    source = tmp_path / "projection.cpp"
    source.write_text("""#include <cassert>
#include <ftt/ftt.h>
""" + body + """
int main() {
    float values[64];
    unsigned char weights[3][34]{};
    float out[6] = {-1, -1, -1, -1, -1, -1};
    for (int n = 0; n < 3; ++n) {
        ftt::quant::detail::write_u16(weights[n], ftt::f32_to_f16(float(n + 1)));
        for (int k = 0; k < 32; ++k) weights[n][2 + k] = 1;
    }
    for (int k = 0; k < 64; ++k) values[k] = k < 32 ? 1.f : .5f;
    project(values, &weights[0][0], out);
    assert(out[0] == 32 && out[1] == -1 && out[2] == 96);
    assert(out[3] == 16 && out[4] == -1 && out[5] == 48);
}
""")
    binary = tmp_path / "projection"
    subprocess.run([
        compiler, "-std=c++17", "-DFTT_ARCH_HEXAGON", "-fno-exceptions", "-fno-rtti",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
