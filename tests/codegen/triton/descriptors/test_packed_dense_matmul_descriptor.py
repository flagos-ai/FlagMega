# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from flagmega.codegen.triton.kernel_call_renderers import _dense_matmul_call
from flagmega.codegen.triton.templates import (
    KernelTemplateSpec,
    TritonTemplateRegistry,
)


def _abi(
        logical_shape,
        local_shape,
        scalar_strides,
        *,
        scalar_lane_shape=(),
):
    lane_count = 1
    for extent in scalar_lane_shape:
        lane_count *= extent
    return {
        "storage": "rdata",
        "pool_byte_offset": 512,
        "storage_kind": "canonical_global",
        "scalar_dtype": "bfloat16",
        "scalar_itemsize": 2,
        "logical_shape": tuple(logical_shape),
        "local_capacity_shape": tuple(local_shape),
        "active_shape_expressions": tuple(str(value) for value in local_shape),
        "logical_coordinate_expressions": tuple(f"local_coord_{axis}" for axis in range(len(logical_shape))),
        "scalar_storage_strides": tuple(scalar_strides),
        "scalar_lane_shape": tuple(scalar_lane_shape),
        "scalar_lane_count": lane_count,
        "component_stride_elements": 0,
        "component_stride_scalar_elements": 0,
        "coordinate_space": "canonical_global",
    }


def _parameter(name, abi):
    return {
        "formal": name,
        "buffers": [{"abi": abi, "runtime_argument": "rdata"}],
    }


def test_packed_descriptor_pipeline_template_maps_physical_tile_to_local_nk():
    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec(
        "dense_matmul",
        "packed_tensor_descriptor_smem_pipeline_gemv",
        "nvidia",
        "sm90",
    )
    source = registry.render_kernel(spec, {}).source
    path = Path(registry.root, registry.resolve(spec))
    template = "\n".join(
        (path.parent / name).read_text()
        for name in (path.name, "_descriptor_producer.py.jinja", "_descriptor_gemv_consumer.py.jinja")
    )

    compile(source, "packed_tensor_descriptor_smem_pipeline_gemv.py", "exec")
    assert "tle.gpu.copy(" in template
    assert "call.descriptor_offsets" in template
    assert "dense_stage_k // 16" in template
    assert "dense_local_n // 8" in template
    assert "tle.gpu.BlockEncoding(" in template
    assert "loop_unroll_factor={{ call.reduction_unroll }}" in template
    assert "qwen" not in source.lower()
