# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton schedule selection over the shared analytical hardware model."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from math import ceil, inf

from flagmega.contracts.hardware_model import CostCalibration, HardwareModel
from flagmega.contracts.schedule_solver import ScheduleCandidate, ScheduleProblem, ScheduleScore, ScheduleSolver


@dataclass(frozen=True)
class NumericalFidelity:
    """For constraints, true order/accumulation flags require that property."""

    exact_k_order: bool = False
    fp32_accum: bool = True
    lossy_act_quant: bool = False

    def accepts(self, actual: NumericalFidelity) -> bool:
        return ((not self.exact_k_order or actual.exact_k_order)
                and (not self.fp32_accum or actual.fp32_accum)
                and (self.lossy_act_quant or not actual.lossy_act_quant))

    @classmethod
    def for_rounding(cls, contract: str) -> NumericalFidelity:
        if contract not in {"exact", "ggml_ordered", "relaxed"}:
            raise ValueError(f"Unknown rounding contract {contract!r}.")
        return cls(exact_k_order=contract != "relaxed", lossy_act_quant=contract == "relaxed")


DEFAULT_FIDELITY = NumericalFidelity()


@dataclass(frozen=True)
class ScheduleConfig:
    algorithm: str
    block_m: int
    block_n: int
    block_k: int
    split_k: int = 1
    num_warps: int = 1
    num_stages: int = 1
    vector_width: int = 1
    use_pdl: bool = False
    use_tma: bool = False
    persistent: bool = False
    workspace_bytes: int = 0
    eviction_policy: str = "normal"
    fidelity: NumericalFidelity = DEFAULT_FIDELITY

    def to_data(self) -> dict[str, object]:
        """Serialize the selected geometry and numerical contract together."""
        return asdict(self)

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> ScheduleConfig:
        fields = dict(data)
        fidelity = fields.pop("fidelity", {})
        if not isinstance(fidelity, Mapping):
            raise ValueError("Schedule fidelity must be a mapping.")
        return cls(**fields, fidelity=NumericalFidelity(**fidelity))

    @property
    def candidate(self) -> ScheduleCandidate:
        return ScheduleCandidate(
            self.block_m, self.block_n, self.block_k, self.split_k,
            self.num_warps, self.num_stages, self.vector_width, self.use_pdl,
            "swizzled_mma" if self.algorithm == "mma_gemm" else None,
        )


class TritonScheduler:
    """Rank legal tiles and carry the numerical properties into code generation."""

    def __init__(self, hardware: HardwareModel, calibration: CostCalibration | None = None):
        self.hardware = hardware
        self.solver = ScheduleSolver(hardware, calibration)

    def configurations(
        self, problem: ScheduleProblem, *, fidelity: NumericalFidelity = DEFAULT_FIDELITY,
        allow_split_k: bool = True, allow_pdl: bool = True,
    ) -> Iterable[ScheduleConfig]:
        m, n, _ = problem.dimensions
        for tile in self.solver.candidates(problem):
            if tile.use_pdl and not allow_pdl:
                continue
            if tile.split_k > 1 and (not allow_split_k or fidelity.exact_k_order):
                continue
            if fidelity.exact_k_order and tile.layout_hint:
                continue
            if not problem.is_reduction:
                algorithm = "pointwise"
            elif fidelity.exact_k_order:
                algorithm = "ordered_reduction"
            elif tile.layout_hint:
                algorithm = "mma_gemm"
            else:
                algorithm = "splitk_gemv" if tile.split_k > 1 else "warp_gemv"
            yield ScheduleConfig(
                algorithm, tile.tile_m, 1 << (tile.tile_n - 1).bit_length(), tile.tile_k, tile.split_k,
                tile.num_warps, tile.num_stages, tile.vector_width, tile.use_pdl,
                workspace_bytes=m * n * tile.split_k * 4 if tile.split_k > 1 else 0,
                fidelity=NumericalFidelity(exact_k_order=algorithm in {"ordered_reduction", "pointwise"}),
            )

    def evaluate(
        self, problem: ScheduleProblem, config: ScheduleConfig,
        *, fidelity: NumericalFidelity = DEFAULT_FIDELITY,
    ) -> ScheduleScore:
        if not fidelity.accepts(config.fidelity):
            return ScheduleScore(False, "Schedule violates the numerical fidelity contract.")
        if any(type(extent) is not int or extent < 1 or extent & (extent - 1)
               for extent in (config.block_m, config.block_n, config.block_k)):
            return ScheduleScore(False, "Triton tile extents must be powers of two.")
        if config.fidelity.exact_k_order and (config.split_k != 1 or config.algorithm == "mma_gemm"):
            return ScheduleScore(False, "This reduction cannot preserve K order.")
        for enabled, feature in ((config.use_tma, "tma"), (config.persistent, "cooperative_grid")):
            if enabled and not self.hardware.supports(feature):
                return ScheduleScore(False, f"Schedule requires {feature}.")
        return self.solver.evaluate(problem, config.candidate)

    def solve(
        self, problem: ScheduleProblem, configurations: Iterable[ScheduleConfig] | None = None,
        *, fidelity: NumericalFidelity = DEFAULT_FIDELITY,
        allow_split_k: bool = True, allow_pdl: bool = True,
    ) -> tuple[ScheduleConfig, ScheduleScore]:
        options = (self.configurations(problem, fidelity=fidelity, allow_split_k=allow_split_k, allow_pdl=allow_pdl)
                   if configurations is None else configurations)
        scored = (
            (config, self.evaluate(problem, config, fidelity=fidelity))
            for config in options
            if (allow_split_k or config.split_k == 1) and (allow_pdl or not config.use_pdl)
        )
        best = min((pair for pair in scored if pair[1].feasible),
                   key=lambda pair: pair[1].total_us, default=None)
        if best is None:
            raise ValueError(f"No feasible Triton schedule for {problem.op_kind!r}.")
        return best


def legacy_fidelity_tier(parameters, facts, alternatives, *, comparable_fields, rounding_fields):
    """Translate a legacy catalog's paired rounding choices to fidelity tiers."""
    lossy = facts.get("activation_requantization") == "lossy_q8_1"
    relaxed = any(
        parameters.get(key) is False and any(
            other.get(key) is True and all(other.get(field) == parameters.get(field) for field in comparable_fields)
            for other in alternatives
        )
        for key in rounding_fields
    )
    actual = NumericalFidelity(lossy_act_quant=lossy or relaxed)
    return 0 if NumericalFidelity().accepts(actual) else 2


def legacy_launch_resources(capability, *, warps, registers, shared, max_ctas):
    """Resource accounting for legacy catalog launches with fixed register caps."""
    threads = warps * capability.warp_size
    if threads > capability.max_threads_per_block or shared > capability.max_shared_memory_bytes:
        return 0
    allocated = ceil(registers / 8) * 8
    return max(1, min(max_ctas, capability.max_threads_per_sm // threads,
                      capability.max_registers_per_sm // (allocated * threads),
                      capability.max_shared_memory_bytes // shared if shared else max_ctas))


def packed_gemv_register_tile(schedule: ScheduleConfig, registers_per_unit: int) -> int:
    """Budget the FP32 accumulator and a live weight tile for packed GEMV."""
    # Keep space for addressing and the reduction. A tile that uses the
    # entire register file for these values has no spill-free allocation.
    max_columns = (registers_per_unit - 1) // (2 * schedule.block_k)
    if max_columns < 1:
        raise ValueError("Packed GEMV needs enough registers for one K tile.")
    return min(schedule.block_n, 1 << (max_columns.bit_length() - 1))


def score_catalog_matmul(hardware, dimensions, dtypes, parameters, geometry, *, matrix_instructions):
    """Score a declared dense catalog tile through the same analytical solver."""
    block_k = parameters.get("block_k")
    block_n = parameters.get("tile_n", parameters.get("block_n"))
    if block_k is None or block_n is None:
        return inf
    m, n, k = dimensions
    lhs, rhs, output = dtypes
    problem = ScheduleProblem("matmul", m=m, n=n, k=k, dtype=lhs, weight_dtype=rhs, output_dtype=output)
    warps = (geometry.num_warps if geometry is not None else None) or parameters.get("num_warps", 4)
    config = ScheduleConfig(
        "mma_gemm" if matrix_instructions else "warp_gemv",
        parameters.get("block_m", 1), block_n, block_k,
        split_k=parameters.get("split_k", 1),
        num_warps=warps, num_stages=parameters.get("num_stages", 1),
    )
    return TritonScheduler(hardware).evaluate(problem, config).total_us
