# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


@pytest.mark.parametrize("family",
                         ["pad", "slice", "repack", "concat", "broadcast_to", "softmax", "reduce_sum", "top_k"])
def test_tensor_transform_template_can_render_without_a_package_call_list(family):
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(family, "portable", "nvidia", "sm90"), {}).source
    compile(source, f"{family}.py", "exec")
    assert f"# flagmega-kernel: {family}/portable platform=generic" in source
