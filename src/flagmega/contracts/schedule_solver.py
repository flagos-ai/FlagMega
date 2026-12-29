# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rank parametric tile schedules using declared hardware resources and rates."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import product
from math import inf, lcm

from flagmega.contracts.hardware_model import CostCalibration, HardwareModel
from flagmega.contracts.schedule_heuristics import heuristic_candidates
from flagmega.contracts.schedule_tuning import ScheduleTuningTable, default_tuning_table
from flagmega.ir.types.data_type import DType, data_type
from flagmega.ir.types.quantized_type import quant_encoding

_LOCAL_MEMORY = frozenset({"smem", "lds", "vtcm", "sram", "tcm", "ub"})
_MATRIX_OPS = frozenset({"matmul", "grouped_matmul", "nn.matmul", "math.matmul", "nn.grouped_matmul"})
_ATTENTION_OPS = frozenset({"attention", "paged_attention", "nn.paged_attention"})


def _ceildiv(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _powers(limit: int) -> Iterator[int]:
    return (1 << power for power in range(limit.bit_length()))


def _tiles(quantum: int, extent: int, limit: int) -> tuple[int, ...]:
    return tuple(quantum * multiple for multiple in _powers(max(1, min(limit, extent) // quantum)))


@dataclass(frozen=True)
class ScheduleProblem:
    """Use concrete sizes or the selected evaluation point of a ragged bucket.

    Alignment is in bytes. Intermediate bytes are the read and write traffic
    of boundaries between the unfused operations.
    """

    op_kind: str
    m: int = 1
    n: int = 1
    k: int = 1
    dtype: DType | str = DType.FLOAT32
    weight_dtype: DType | str | None = None
    output_dtype: DType | str | None = None
    activation_encoding: str | None = None
    weight_encoding: str | None = None
    fusion_role: str | None = None
    alignment: int = 1
    tokens: int | None = None
    heads: int = 1
    head_dim: int | None = None
    fused_ops: int = 1
    intermediate_bytes: int = 0
    nbytes: int | None = None
    elements: int | None = None

    def __post_init__(self):
        sizes = (self.m, self.n, self.k, self.heads, self.alignment, self.fused_ops)
        sizes += tuple(value for value in (self.tokens, self.head_dim, self.nbytes, self.elements) if value is not None)
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Schedule extents, alignment and operation counts must be positive integers.")
        if self.alignment & (self.alignment - 1) or self.intermediate_bytes < 0:
            raise ValueError("Invalid schedule alignment or intermediate traffic.")
        for name in ("dtype", "weight_dtype", "output_dtype"):
            object.__setattr__(self, name, data_type(getattr(self, name) or self.dtype))

    @property
    def dimensions(self) -> tuple[int, int, int]:
        rows = self.tokens if self.tokens is not None else self.m
        if self.op_kind in _ATTENTION_OPS:
            return rows * self.heads, self.n, self.head_dim or self.k
        return rows, self.n, self.k

    @property
    def effective_elements(self) -> int:
        if self.elements is not None:
            return self.elements
        m, n, _ = self.dimensions
        return m * n

    @property
    def effective_nbytes(self) -> int:
        if self.nbytes is not None:
            return self.nbytes
        return self.effective_elements * self.dtype.itemsize

    @property
    def is_reduction(self) -> bool:
        return self.op_kind in _MATRIX_OPS or self.op_kind in _ATTENTION_OPS

    @property
    def reduction_group(self) -> int:
        return lcm(*(quant_encoding(name).block_elements for name in
                     (self.activation_encoding, self.weight_encoding) if name is not None))


_SUPPORTED_CLUSTER_SIZES = frozenset({1, 2, 4, 8, 16})
_SUPPORTED_PROGRAM_KINDS = frozenset({"ordinary", "persistent"})


@dataclass(frozen=True)
class ScheduleCandidate:
    tile_m: int
    tile_n: int
    tile_k: int
    split_k: int = 1
    num_warps: int = 1
    num_stages: int = 1
    vector_width: int = 1
    use_pdl: bool = False
    layout_hint: str | None = None
    maxnreg: int | None = None
    cluster_size: int = 1
    program_kind: str | None = None
    num_blocks: int | None = None
    ctas_per_sm: int | None = None

    def __post_init__(self) -> None:
        if type(self.cluster_size) is not int or self.cluster_size not in _SUPPORTED_CLUSTER_SIZES:
            raise ValueError(
                f"cluster_size must be a power of two in {sorted(_SUPPORTED_CLUSTER_SIZES)}, "
                f"got {self.cluster_size!r}."
            )
        if self.program_kind is not None and self.program_kind not in _SUPPORTED_PROGRAM_KINDS:
            raise ValueError(
                f"program_kind must be one of {sorted(_SUPPORTED_PROGRAM_KINDS)} or None, "
                f"got {self.program_kind!r}."
            )
        for name in ("num_blocks", "ctas_per_sm"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None, got {value!r}.")
        if self.program_kind == "ordinary" and self.num_blocks is not None:
            raise ValueError("Ordinary program_kind cannot set num_blocks; use program_kind='persistent'.")


@dataclass(frozen=True)
class ScheduleScore:
    """Analytical latency terms in microseconds and utilization as fractions."""

    feasible: bool
    reason: str = ""
    total_us: float = inf
    roofline_us: float = inf
    l2_penalty: float = 0
    wave_efficiency: float = 0
    occupancy: float = 0
    launch_overhead_us: float = 0


def _row_bytes(width: int, dtype, encoding: str | None) -> int:
    if encoding is None:
        return width * dtype.itemsize
    quant = quant_encoding(encoding)
    return _ceildiv(width, quant.block_elements) * quant.block_bytes


class ScheduleSolver:
    """Generate legal tile choices and score them deterministically.

    Missing published rates omit the corresponding roofline term. Unknown cache
    performance gives no cache credit. Unknown launch latency gives no launch
    credit. Scores are analytical and express the data available in the profile.
    """

    def __init__(
        self,
        hardware: HardwareModel,
        calibration: CostCalibration | None = None,
        *,
        tuning: ScheduleTuningTable | None = None,
        mode: str = "heuristic",
    ):
        if mode not in {"heuristic", "exhaustive"}:
            raise ValueError(f"Unsupported ScheduleSolver mode {mode!r}; expected 'heuristic' or 'exhaustive'.")
        self.hardware = hardware
        self.calibration = calibration or hardware.calibration
        self.tuning = default_tuning_table() if tuning is None else tuning
        self._builtin_tuning = ScheduleTuningTable(rules=hardware.schedule_rules)
        self.mode = mode
        self._solve_cache: dict[ScheduleProblem, tuple[ScheduleCandidate, ScheduleScore]] = {}
        self.cache_hits = 0
        self.tuning_hits = 0
        self._local = next((tier for tier in hardware.memory_hierarchy if tier.name in _LOCAL_MEMORY), None)
        self._l2 = next((tier for tier in hardware.memory_hierarchy if tier.name == "l2"), None)
        self._compute = hardware.compute
        self._units = self._compute.count or 1
        self._subgroup = min(self._compute.warp_or_lane_width, self._compute.max_threads_per_block)

    def _vector_limit(self, problem: ScheduleProblem) -> int:
        native = (self._compute.vector_width_bits or 0) // 8
        if self.hardware.execution_model == "simt" and self._local is not None:
            native = max(native, self._local.alignment_bytes)
        return max(1, min(problem.alignment, native) // problem.dtype.itemsize)

    def _staging_bytes(self, problem: ScheduleProblem, candidate: ScheduleCandidate) -> int:
        if not problem.is_reduction:
            return 0
        tm, tn, tk = candidate.tile_m, candidate.tile_n, candidate.tile_k
        return candidate.num_stages * (
            tm * _row_bytes(tk, problem.dtype, problem.activation_encoding)
            + tn * _row_bytes(tk, problem.weight_dtype, problem.weight_encoding)
        )

    def candidates(
        self, problem: ScheduleProblem, *, mode: str | None = None,
    ) -> Iterator[ScheduleCandidate]:
        selected_mode = self.mode if mode is None else mode
        if selected_mode == "heuristic":
            yield from heuristic_candidates(self.hardware, problem)
            return
        if selected_mode != "exhaustive":
            raise ValueError(
                f"Unsupported ScheduleSolver mode {selected_mode!r}; expected 'heuristic' or 'exhaustive'."
            )
        m, n, k = problem.dimensions
        lanes = max(self._compute.warp_or_lane_width, self._vector_limit(problem))
        group = problem.reduction_group
        matrix_shapes = self.hardware.mma_shapes_for(problem.dtype) if problem.op_kind in _MATRIX_OPS else ()
        bases = [(1, max(1, min(n, lanes)), group, None)]
        bases.extend((tm, tn, lcm(tk, group), "swizzled_mma") for tm, tn, tk in sorted(matrix_shapes))
        vector_widths = tuple(_powers(self._vector_limit(problem)))
        emitted = set()
        for min_m, min_n, min_k, layout in bases:
            # Tile extents scale by execution width. Staging depth is double
            # buffered only when explicitly supported by the local memory tier.
            max_stages = 2 if self._local and self._local.supports_async_dma and problem.is_reduction else 1
            for tm, tn, tk in product(
                _tiles(min_m, m, lanes), _tiles(min_n, n, lanes * min_n),
                _tiles(min_k, k, lcm(lanes, min_k)) if problem.is_reduction else (1,),
            ):
                grid = _ceildiv(m, tm) * _ceildiv(n, tn)
                splits = min(_ceildiv(self._units, grid), _ceildiv(k, tk)) if problem.op_kind in _MATRIX_OPS else 1
                warp_limit = min(self._compute.max_threads_per_block, max(self._subgroup, tm * tn)) // self._subgroup
                for split, warps, stages, vector in product(
                    _powers(splits), _powers(warp_limit), range(1, max_stages + 1), vector_widths,
                ):
                    candidate = ScheduleCandidate(tm, tn, tk, split, warps, stages, vector, False, layout)
                    if candidate not in emitted:
                        emitted.add(candidate)
                        yield candidate
                        if self.hardware.supports("pdl") and problem.fusion_role is not None:
                            yield ScheduleCandidate(tm, tn, tk, split, warps, stages, vector, True, layout)

    def _resources(self, problem: ScheduleProblem, candidate: ScheduleCandidate) -> tuple[str, float]:
        c = candidate
        sizes = (c.tile_m, c.tile_n, c.tile_k, c.split_k, c.num_warps, c.num_stages, c.vector_width)
        if any(type(size) is not int or size < 1 for size in sizes):
            return "Tile, launch and pipeline dimensions must be positive integers.", 0
        if c.maxnreg is not None and (type(c.maxnreg) is not int or c.maxnreg < 1):
            return "Register cap maxnreg must be a positive integer.", 0
        if self._compute.max_warps_per_block is not None and c.num_warps > self._compute.max_warps_per_block:
            return "Warps per block exceed the compute-unit warp cap.", 0
        if any(encoding is not None and encoding not in self.hardware.quant_encodings
               for encoding in (problem.activation_encoding, problem.weight_encoding)):
            return "Unsupported quantization encoding.", 0
        threads = c.num_warps * self._subgroup
        if threads > self._compute.max_threads_per_block:
            return "Threads per block exceed the compute-unit limit.", 0
        _, _, k = problem.dimensions
        group = problem.reduction_group
        if c.layout_hint == "swizzled_mma" and not any(
            c.tile_m % tm == c.tile_n % tn == c.tile_k % tk == 0
            for tm, tn, tk in self.hardware.mma_shapes_for(problem.dtype)
        ):
            return "Tile is incompatible with the declared matrix instruction shapes.", 0
        if problem.is_reduction and (c.tile_k % group or c.split_k > _ceildiv(k, c.tile_k)):
            return "Reduction tiles or split count violate group boundaries.", 0
        if c.split_k > 1 and problem.op_kind not in _MATRIX_OPS:
            return "This operation does not support independent reduction splits.", 0
        vector_extent = c.tile_k if problem.is_reduction else c.tile_n
        if (c.vector_width & (c.vector_width - 1) or c.vector_width > self._vector_limit(problem)
                or vector_extent % c.vector_width):
            return "Vector width exceeds alignment or lane limits.", 0
        if c.use_pdl and (not self.hardware.supports("pdl") or problem.fusion_role is None):
            return "Dependent launch is unavailable for this operation.", 0

        resident_threads = self._compute.max_resident_threads or self._compute.max_threads_per_block
        resident = resident_threads // threads
        if self._compute.max_blocks_per_unit is not None:
            resident = min(resident, self._compute.max_blocks_per_unit)
        if self._compute.registers_per_unit is not None:
            # One accumulator per output and one staged operand vector per lane.
            word_bytes = DType.FLOAT32.itemsize
            accumulators = _ceildiv(c.tile_m * c.tile_n, threads)
            accumulator_words = _ceildiv(max(problem.output_dtype.itemsize, word_bytes), word_bytes)
            operand_bytes = problem.dtype.itemsize + (problem.weight_dtype.itemsize if problem.is_reduction else 0)
            operand_words = _ceildiv(c.vector_width * operand_bytes, word_bytes)
            registers = c.maxnreg if c.maxnreg is not None else accumulators * accumulator_words + operand_words
            simultaneous = self._compute.registers_per_unit // (registers * threads)
            resident = min(resident, simultaneous)
        staging = self._staging_bytes(problem, c)
        if self._local is not None and staging:
            resident = min(resident, self._local.capacity_bytes // staging)
        if not resident:
            return "Tile exceeds the register, thread or local-memory budget.", 0
        return "", resident * threads / resident_threads

    def _traffic(self, problem: ScheduleProblem, c: ScheduleCandidate) -> tuple[int, int, int]:
        m, n, k = problem.dimensions
        output = m * n * problem.output_dtype.itemsize
        if problem.is_reduction:
            left = m * _row_bytes(k, problem.dtype, problem.activation_encoding)
            right = n * _row_bytes(k, problem.weight_dtype, problem.weight_encoding)
            if problem.op_kind in _ATTENTION_OPS:
                right *= 2  # Read both key and value.
                output = m * k * problem.output_dtype.itemsize
            compulsory = left + right + output
            repeated = left * (_ceildiv(n, c.tile_n) - 1) + right * (_ceildiv(m, c.tile_m) - 1)
            if c.split_k > 1:
                compulsory += 2 * c.split_k * m * n * DType.FLOAT32.itemsize
            operations = (4 if problem.op_kind in _ATTENTION_OPS else 2) * m * n * k
        else:
            compulsory = m * n * problem.dtype.itemsize + output
            repeated, operations = 0, m * n
        if problem.fusion_role is None:
            compulsory += problem.intermediate_bytes
        operations += (problem.fused_ops - 1) * m * n
        return compulsory, repeated, operations

    def evaluate(self, problem: ScheduleProblem, candidate: ScheduleCandidate) -> ScheduleScore:
        reason, occupancy = self._resources(problem, candidate)
        if reason:
            return ScheduleScore(False, reason)
        c = candidate
        m, n, k = problem.dimensions
        grid = _ceildiv(m, c.tile_m) * _ceildiv(n, c.tile_n) * c.split_k
        wave = grid / (_ceildiv(grid, self._units) * self._units)
        useful = m * n / (_ceildiv(m, c.tile_m) * c.tile_m * _ceildiv(n, c.tile_n) * c.tile_n)
        if problem.is_reduction:
            useful *= k / (_ceildiv(k, c.tile_k) * c.tile_k)
        compulsory, reuse, work = self._traffic(problem, c)
        peak = self.hardware.peak_tflops_for(problem.dtype)
        if not peak and (problem.weight_encoding or problem.activation_encoding):
            peak = self._compute.peak_tops or 0
        compute_us = work / (peak * 1_000_000 * self.calibration.compute_efficiency * useful) if peak else 0
        bandwidth = self.hardware.hbm_bandwidth_gbps
        if not bandwidth:
            bandwidth = next((tier.bandwidth_gbps for tier in self.hardware.memory_hierarchy
                              if tier.bandwidth_gbps is not None), 0)
        rate = bandwidth * self.calibration.bandwidth_efficiency * 1000
        cache_rate = (self._l2.bandwidth_gbps or 0) * 1000 if self._l2 else 0
        hit_rate = min(1, self._l2.capacity_bytes / compulsory) if cache_rate > rate and rate else 0
        penalty = reuse * (1 - hit_rate) / rate if rate else 0
        cache_us = reuse * hit_rate / cache_rate if hit_rate else 0
        memory_us = (compulsory / rate if rate else 0) + penalty + cache_us
        roofline = max(compute_us, memory_us)
        if not (peak or rate):
            return ScheduleScore(False, "The hardware profile declares no usable compute or memory rate.")
        launch = self.calibration.launch_overhead_us or 0
        first_launch = self.calibration.dependent_launch_overhead_us if c.use_pdl else None
        extra_launches = (0 if problem.fusion_role else problem.fused_ops - 1) + (c.split_k > 1)
        launch_us = (launch if first_launch is None else first_launch) + extra_launches * launch
        return ScheduleScore(True, total_us=roofline / (wave * occupancy) + launch_us,
                             roofline_us=roofline, l2_penalty=penalty, wave_efficiency=wave,
                             occupancy=occupancy, launch_overhead_us=launch_us)

    def tuning_overrides(self, problem: ScheduleProblem) -> tuple[ScheduleCandidate, ...]:
        """Return external tuning overrides first, followed by target TOML [[schedule_rules]]."""
        external = self.tuning.lookup(self.hardware.target_name, problem)
        builtin = self._builtin_tuning.lookup(self.hardware.target_name, problem)
        return (*external, *builtin)

    def solve(
        self, problem: ScheduleProblem, candidates: Iterable[ScheduleCandidate] | None = None,
    ) -> tuple[ScheduleCandidate, ScheduleScore]:
        """Return the first minimum-cost feasible choice in a deterministic space.

        Lookup priority when ``candidates`` is omitted:
        1. Memoized per-problem cache (O(1) across repeated layers).
        2. Declarative config override table (``ScheduleTuningTable``).
        3. Hardware-agnostic Python heuristic space (falls back to exhaustive only
           if no heuristic candidate is resource-feasible).
        """
        if candidates is not None:
            options = ((candidate, self.evaluate(problem, candidate)) for candidate in candidates)
            best = min((pair for pair in options if pair[1].feasible), key=lambda pair: pair[1].total_us, default=None)
            if best is None:
                raise ValueError(f"No feasible schedule for {problem.op_kind!r}.")
            return best

        cached = self._solve_cache.get(problem)
        if cached is not None:
            self.cache_hits += 1
            return cached

        for override in self.tuning_overrides(problem):
            score = self.evaluate(problem, override)
            if score.feasible:
                result = (override, score)
                self._solve_cache[problem] = result
                self.tuning_hits += 1
                return result

        space = self.candidates(problem)
        options = ((candidate, self.evaluate(problem, candidate)) for candidate in space)
        best = min((pair for pair in options if pair[1].feasible), key=lambda pair: pair[1].total_us, default=None)
        if best is None and self.mode == "heuristic":
            exhaustive = ((c, self.evaluate(problem, c)) for c in self.candidates(problem, mode="exhaustive"))
            best = min((pair for pair in exhaustive if pair[1].feasible),
                       key=lambda pair: pair[1].total_us, default=None)
        if best is None:
            raise ValueError(f"No feasible schedule for {problem.op_kind!r}.")
        self._solve_cache[problem] = best
        return best


def validate_schedule_rule(hardware: HardwareModel, rule: object) -> str | None:
    """Validate that a ``ScheduleTuningRule`` is resource-feasible on ``hardware``."""
    from flagmega.contracts.schedule_tuning import ScheduleTuningRule

    if not isinstance(rule, ScheduleTuningRule):
        return f"Expected ScheduleTuningRule, got {type(rule).__name__}."
    if rule.target is not None and rule.target != hardware.target_name:
        return f"Rule target {rule.target!r} does not match hardware {hardware.target_name!r}."
    c = rule.candidate
    op_kind = rule.op_kind or "matmul"
    m = rule.m_range[0] if rule.m_range else c.tile_m
    n = rule.n_range[0] if rule.n_range else c.tile_n
    min_k = c.tile_k * c.split_k
    k = max(rule.k_range[0], min(rule.k_range[1], min_k)) if rule.k_range else min_k
    dtype = data_type(rule.dtype or DType.FLOAT32)
    alignment = max(16, c.vector_width * dtype.itemsize)
    alignment = 1 << (alignment - 1).bit_length()
    problem = ScheduleProblem(
        op_kind=op_kind,
        m=m,
        n=n,
        k=k,
        dtype=dtype,
        weight_encoding=rule.weight_encoding,
        activation_encoding=rule.activation_encoding,
        fusion_role=rule.fusion_role or ("matmul_epilogue" if c.use_pdl else None),
        alignment=alignment,
    )
    reason, _ = ScheduleSolver(hardware)._resources(problem, c)
    return reason or None
