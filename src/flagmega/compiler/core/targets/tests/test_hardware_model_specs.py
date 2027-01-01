# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path

import pytest

import flagmega.compiler.targets
from flagmega import ir
from flagmega.contracts import TargetPlugin
from flagmega.compiler.targets import get_target, target_names
from flagmega.compiler.core.targets.hardware_model import ComputeUnitSpec, HardwareModel, MemoryTierSpec, load_hardware_model

_SPEC_ROOT = Path(flagmega.compiler.targets.__file__).parent
_SPEC_FILES = sorted(_SPEC_ROOT.glob("*/*.toml"))


@pytest.mark.parametrize("path", _SPEC_FILES, ids=lambda path: path.relative_to(_SPEC_ROOT).as_posix())
def test_hardware_spec(path):
    model = load_hardware_model(path)
    assert isinstance(model, HardwareModel)
    assert model.vendor == path.parent.name
    assert model.arch == path.stem
    assert model.reference_device and model.sources
    assert model.default_backend in model.supported_backends
    assert model.compute.max_threads_per_block > 0
    assert model.compute.warp_or_lane_width > 0
    assert model.compute.count is None or model.compute.count > 0
    assert model.sram_capacity_bytes > 0
    for tier in model.memory_hierarchy:
        assert model.memory_tier(tier.name) is tier
        assert tier.capacity_bytes > 0
        assert tier.bandwidth_gbps is None or tier.bandwidth_gbps > 0
        assert tier.alignment_bytes > 0
    for dtype, peak in model.compute.peak_tflops.items():
        assert model.peak_tflops_for(dtype) == peak > 0
    assert model.peak_tflops_for("unknown") == 0
    assert all(model.supports(feature) for feature in model.features)
    assert not model.supports("unknown")
    if model.vendor not in {"enflame", "listenai", 'tsingmicro'}:
        assert model.hbm_bandwidth_gbps > 0
    assert model == load_hardware_model(model.target_name)
    assert model == load_hardware_model(path.relative_to(_SPEC_ROOT).with_suffix("").as_posix())


def test_all_targets_expose_hardware_and_plugin_contract():
    models = {load_hardware_model(path).target_name for path in _SPEC_FILES}
    assert len(models) == len(_SPEC_FILES) == 17
    assert models == set(target_names())
    for name in models:
        plugin = get_target(name)
        model = load_hardware_model(name)
        assert isinstance(plugin, TargetPlugin)
        assert plugin.hardware == model
        assert plugin.hardware.backend_capability is plugin.capability
        assert plugin.cost_calibration() == model.calibration
        assert plugin.supported_quant_encodings() <= set(ir.registered_quant_encodings())
        layout = plugin.preferred_weight_layout("q8_0", "matmul", (32, 128))
        assert isinstance(layout, ir.StorageLayout)
        assert layout.alignment_bytes == model.memory_hierarchy[0].alignment_bytes


def test_hardware_model_rejects_invalid_quantities():
    with pytest.raises(ValueError, match="bandwidth"):
        MemoryTierSpec("hbm", 1024, -5, 16)
    with pytest.raises(ValueError, match="power of two"):
        MemoryTierSpec("hbm", 1024, 8, 12)
    with pytest.raises(ValueError, match="peak throughput"):
        ComputeUnitSpec("compute", warp_or_lane_width=32, max_threads_per_block=1024, peak_tflops={"fp32": 0})
    model = load_hardware_model("nvidia-sm90")
    with pytest.raises(ValueError, match="uniquely named"):
        replace(model, memory_hierarchy=model.memory_hierarchy * 2)
    with pytest.raises(KeyError, match="missing"):
        model.memory_tier("missing")
    assert model.peak_tflops_for(ir.DType.BFLOAT16) == model.peak_tflops_for("bf16") > 0


def test_sm120_gqa_compiler_and_runtime_launch_defaults_agree():
    from flagmega.compiler.core.codegen.triton.layout.platforms.nvidia.sm120 import gqa_decode_config
    from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia import sm120

    assert sm120.DEFAULT_DECODE_PARAMETERS == gqa_decode_config.DEFAULT_DECODE_PARAMETERS
    assert sm120.MULTIROW_CONFIGS == gqa_decode_config.MULTIROW_CONFIGS
    for rows in range(1, 8):
        for geometry in ((24, 4, 256, 256), (8, 2, 128, 32)):
            assert sm120.multirow_config(rows, *geometry) == gqa_decode_config.multirow_config(rows, *geometry)


def test_builtin_ops_use_core_namespaces():
    from flagmega.ir.ops.registry import definitions

    assert {op.op_name.partition(".")[0] for op in definitions()} <= {
        "builtin", "control", "distributed", "math", "mem", "nn", "shapes", "tensors", "tir"
    }
