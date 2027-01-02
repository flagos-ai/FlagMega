# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target hardware data shared by the compiler and target plugins."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from flagmega.contracts.fusion_policy import FusionProfile

if TYPE_CHECKING:
    from flagmega.contracts.schedule_tuning import ScheduleTuningRule


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True)
class MemoryTierSpec:
    name: str
    capacity_bytes: int
    bandwidth_gbps: float | None
    alignment_bytes: int
    supports_async_dma: bool = False

    def __post_init__(self):
        _positive_int(self.capacity_bytes, "Memory tier capacity")
        if self.bandwidth_gbps is not None:
            _positive(self.bandwidth_gbps, "Memory tier bandwidth")
        _positive_int(self.alignment_bytes, "Memory tier alignment")
        if self.alignment_bytes & (self.alignment_bytes - 1):
            raise ValueError("Memory tier alignment must be a power of two.")
        if type(self.supports_async_dma) is not bool:
            raise ValueError("Memory tier DMA support must be boolean.")


@dataclass(frozen=True)
class ComputeUnitSpec:
    name: str
    warp_or_lane_width: int
    max_threads_per_block: int
    count: int | None = None
    vector_width_bits: int | None = None
    peak_tops: float | None = None
    peak_tflops: Mapping[str, float] = field(default_factory=dict)
    mma_shapes: Mapping[str, tuple[tuple[int, int, int], ...]] = field(default_factory=dict)
    max_resident_threads: int | None = None
    registers_per_unit: int | None = None
    max_blocks_per_unit: int | None = None
    max_warps_per_block: int | None = None

    def __post_init__(self):
        for name in ("count", "vector_width_bits", "warp_or_lane_width", "max_threads_per_block",
                     "max_resident_threads", "registers_per_unit", "max_blocks_per_unit", "max_warps_per_block"):
            value = getattr(self, name)
            if value is not None:
                _positive_int(value, name)
        if self.max_resident_threads is not None and self.max_resident_threads < self.max_threads_per_block:
            raise ValueError("Resident thread capacity cannot be smaller than the maximum block.")
        if self.peak_tops is not None:
            _positive(self.peak_tops, "Peak TOPS")
        peaks = dict(self.peak_tflops)
        for dtype, throughput in peaks.items():
            _positive(throughput, f"{dtype} peak throughput")
        shapes = {dtype: tuple(tuple(shape) for shape in sizes) for dtype, sizes in self.mma_shapes.items()}
        if any(len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape)
               for sizes in shapes.values() for shape in sizes):
            raise ValueError("MMA shapes must contain three positive integer dimensions.")
        object.__setattr__(self, "peak_tflops", MappingProxyType(peaks))
        object.__setattr__(self, "mma_shapes", MappingProxyType(shapes))


@dataclass(frozen=True)
class CostCalibration:
    compute_efficiency: float = 1.0
    bandwidth_efficiency: float = 1.0
    launch_overhead_us: float | None = None
    dependent_launch_overhead_us: float | None = None

    def __post_init__(self):
        for name in ("compute_efficiency", "bandwidth_efficiency"):
            value = getattr(self, name)
            _positive(value, name)
            if value > 1.0:
                raise ValueError(f"{name} must be at most one.")
        if self.launch_overhead_us is not None:
            _positive(self.launch_overhead_us, "Launch overhead")
        if self.dependent_launch_overhead_us is not None:
            _positive(self.dependent_launch_overhead_us, "Dependent launch overhead")


@dataclass(frozen=True)
class PolicyThresholds:
    """Declarative target thresholds consumed by portable compiler passes."""

    multi_cta_min_bytes: int | None = None
    default_tensor_tile: int = 1024
    wide_scalar_min_elements: int = 1024
    wide_scalar_tile: int = 1024
    verify_row_task_min_elements: int = 2048
    verify_add_elements: int = 16384
    verify_tile: int = 256
    row_tile_min_rows: int = 8
    row_tile_single_max_rows: int = 4096
    row_tile_target_tasks: int = 1024
    reduce_long_extent_min: int = 256
    reduce_long_row_tile: int = 8
    reduce_short_row_tile: int = 256
    conv_bk_aligned: int = 32
    conv_bk_fallback: int = 16
    norm_single_pass_max_elements: int = 4096
    norm_tiled_min_block: int = 1024
    rounded_gemv_wide_min_n: int = 4096
    rounded_gemv_wide_max_k: int = 512
    rounded_gemv_wide_tile: int = 64
    rounded_gemv_default_tile: int = 4
    swiglu_max_tile: int = 2048
    gated_residual_max_tile: int = 1024
    scalar_vectorize_min_bytes: int | None = None
    repack_avoid_min_bytes: int | None = None
    ordinary_launch_amortization: float = 0.15
    ordinary_weight_stream_overhead: float = 0.22
    ordinary_wave_drain_factor: float = 0.8

    def __post_init__(self):
        for name in (
            "multi_cta_min_bytes",
            "default_tensor_tile",
            "wide_scalar_min_elements",
            "wide_scalar_tile",
            "verify_row_task_min_elements",
            "verify_add_elements",
            "verify_tile",
            "row_tile_min_rows",
            "row_tile_single_max_rows",
            "row_tile_target_tasks",
            "norm_single_pass_max_elements",
            "norm_tiled_min_block",
            "rounded_gemv_wide_min_n",
            "rounded_gemv_wide_max_k",
            "rounded_gemv_wide_tile",
            "rounded_gemv_default_tile",
            "swiglu_max_tile",
            "gated_residual_max_tile",
            "scalar_vectorize_min_bytes",
            "repack_avoid_min_bytes",
        ):
            value = getattr(self, name)
            if value is not None:
                _positive_int(value, name)
        for name in (
            "ordinary_launch_amortization",
            "ordinary_weight_stream_overhead",
            "ordinary_wave_drain_factor",
        ):
            _positive(getattr(self, name), name)


@dataclass(frozen=True)
class CatalogConfig:
    """Declarative target catalog loading policy from target hardware TOML."""

    name: str = ""
    inherit_portable: bool = True
    inherit_from: str = ""
    include_ordinary_decode: bool = False
    use_cost_model: bool = False
    bound_transfer_pipeline: bool = False
    bounded_accurate_trig: bool = False
    allow_ids: tuple[str, ...] = ()
    filter_by_capability: bool = False
    filter_by_triton_template: bool = False
    filter_by_cpp_template: bool = False
    exclude_facts: tuple[str, ...] = ()
    exclude_variants: tuple[str, ...] = ()
    exclude_shared_workspaces: bool = False
    exclude_transfer_pipeline: bool = False
    cap_warps_to_hardware: bool = False
    max_warps_fallback: int | None = None
    noncooperative_env: str = ""
    override_requires_empty: tuple[str, ...] = ()
    override_facts: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    override_contract: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    override_parameters: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    extra_native_ids: tuple[str, ...] = ()
    grids: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "allow_ids",
            "exclude_facts",
            "exclude_variants",
            "override_requires_empty",
            "extra_native_ids",
        ):
            object.__setattr__(self, field_name, tuple(str(v) for v in getattr(self, field_name)))
        for field_name in ("override_facts", "override_contract", "override_parameters"):
            raw = getattr(self, field_name)
            object.__setattr__(self, field_name, {str(k): dict(v) for k, v in dict(raw).items()})
        object.__setattr__(self, "grids", tuple(dict(g) for g in self.grids))


@dataclass(frozen=True)
class KernelImplementationSpec:
    """Declarative target kernel capability entry loaded from target hardware TOML.

    For modern TOML-scheduled targets, schedule parameters (tile sizes,
    num_warps, maxnreg) belong strictly in ``[[schedule_rules]]`` and are
    rejected here by lint.
    """

    family: str
    variant: str
    id: str = ""
    priority: int = 0
    requires: tuple[str, ...] = ()
    requires_feature: str | None = None
    standalone_tasks: bool = False
    weight_encoding: str | None = None
    activation_encoding: str | None = None
    fusion_role: str | None = None
    fusion_kinds: tuple[str, ...] = ()
    kernel_scheme: str | None = None
    parameters: Mapping[str, object] = field(default_factory=dict)
    contract: Mapping[str, object] = field(default_factory=dict)
    facts: Mapping[str, object] = field(default_factory=dict)
    shared_workspaces: tuple[Mapping[str, object], ...] = ()
    transfer_pipeline: Mapping[str, object] | None = None
    when: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.family or not self.variant:
            raise ValueError("Kernel implementation spec requires non-empty family and variant.")
        object.__setattr__(self, "id", self.id or f"tir.{self.family}.{self.variant}")
        object.__setattr__(self, "priority", int(self.priority))
        object.__setattr__(self, "requires", tuple(str(r) for r in self.requires))
        object.__setattr__(self, "fusion_kinds", tuple(str(k) for k in self.fusion_kinds))
        object.__setattr__(self, "parameters", dict(self.parameters))
        object.__setattr__(self, "contract", dict(self.contract))
        object.__setattr__(self, "facts", dict(self.facts))
        object.__setattr__(self, "shared_workspaces", tuple(dict(w) for w in self.shared_workspaces))
        object.__setattr__(
            self, "transfer_pipeline", None if self.transfer_pipeline is None else dict(self.transfer_pipeline),
        )
        object.__setattr__(self, "when", dict(self.when))

    def contract_dict(self) -> dict[str, object]:
        contract: dict[str, object] = dict(self.contract)
        if self.standalone_tasks:
            contract["standalone_tasks"] = True
        if self.requires_feature is not None:
            contract["requires_feature"] = self.requires_feature
        if self.weight_encoding is not None:
            contract["weight_encoding"] = self.weight_encoding
        if self.activation_encoding is not None:
            contract["activation_encoding"] = self.activation_encoding
        if self.fusion_role is not None:
            contract["fusion_role"] = self.fusion_role
        if self.fusion_kinds:
            contract["fusion_kinds"] = self.fusion_kinds
        if self.kernel_scheme is not None:
            contract["kernel_scheme"] = self.kernel_scheme
        return contract


@dataclass(frozen=True)
class HardwareModel:
    target_name: str
    vendor: str
    arch: str
    execution_model: str
    default_backend: str
    supported_backends: frozenset[str]
    compute: ComputeUnitSpec
    memory_hierarchy: tuple[MemoryTierSpec, ...]
    isa_family: str | None = None
    isa_profile: str | None = None
    features: frozenset[str] = frozenset()
    interconnect_gbps: float = 0.0
    calibration: CostCalibration = CostCalibration()
    quant_encodings: frozenset[str] = frozenset()
    reference_device: str = ""
    sources: tuple[str, ...] = ()
    disabled_graph_rewrites: frozenset[str] = frozenset()
    fusion: FusionProfile = FusionProfile()
    schedule_rules: tuple[ScheduleTuningRule, ...] = ()
    implementations: tuple[KernelImplementationSpec, ...] = ()
    catalog: CatalogConfig = CatalogConfig()
    policy_thresholds: PolicyThresholds = PolicyThresholds()
    # The active renderer may require a typed, vendor-specific ABI descriptor.
    # It travels with the configured hardware, outside the board reference data.
    backend_capability: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        for name in ("features", "supported_backends", "quant_encodings", "disabled_graph_rewrites"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "memory_hierarchy", tuple(self.memory_hierarchy))
        object.__setattr__(self, "schedule_rules", tuple(self.schedule_rules))
        object.__setattr__(self, "implementations", tuple(self.implementations))
        if self.default_backend not in self.supported_backends:
            raise ValueError("Hardware model has inconsistent backend support.")
        if self.execution_model not in {"simt", "simd", "vliw_dsp", "npu_tile", "mcu"}:
            raise ValueError(f"Unknown execution model {self.execution_model!r}.")
        names = tuple(tier.name for tier in self.memory_hierarchy)
        if not names or len(names) != len(set(names)):
            raise ValueError("Memory hierarchy must contain uniquely named tiers.")
        if self.interconnect_gbps != 0:
            _positive(self.interconnect_gbps, "Interconnect bandwidth")
        if self.isa_profile is not None and not self.isa_family:
            raise ValueError("Hardware model isa_profile requires isa_family.")

    def memory_tier(self, name: str) -> MemoryTierSpec:
        for tier in self.memory_hierarchy:
            if tier.name == name:
                return tier
        raise KeyError(f"{self.target_name} has no {name!r} memory tier.")

    @property
    def hbm_bandwidth_gbps(self) -> float:
        return next((tier.bandwidth_gbps for tier in self.memory_hierarchy
                     if tier.name in {"hbm", "gddr", "ddr", "psram"} and tier.bandwidth_gbps is not None), 0.0)

    @property
    def sram_capacity_bytes(self) -> int:
        return next((tier.capacity_bytes for tier in self.memory_hierarchy
                     if tier.name in {"sram", "smem", "spm", "lds", "vtcm", "tcm", "ub", "l2"}), 0)

    def peak_tflops_for(self, dtype: object) -> float:
        return self.compute.peak_tflops.get(_rate_dtype(dtype), 0.0)

    def mma_shapes_for(self, dtype: object) -> tuple[tuple[int, int, int], ...]:
        return self.compute.mma_shapes.get(_rate_dtype(dtype), ())

    def supports(self, feature: str) -> bool:
        return feature in self.features


def _rate_dtype(dtype: object) -> str:
    name = str(getattr(dtype, "value", dtype))
    aliases = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16",
               "float8_e4m3fn": "fp8", "float64": "fp64"}
    return aliases.get(name, name)
