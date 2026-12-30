# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose Triton kernel source from family recipes and closed fused regions."""

from __future__ import annotations

import keyword
from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.compiler.core.codegen.triton.program_emitter import GridAxis, KernelLaunch
from flagmega.compiler.core.codegen.triton.scheduler import NumericalFidelity, ScheduleConfig
from flagmega.compiler.core.codegen.triton.traits import arch_primitives, epilogue, prologue
from flagmega.compiler.core.codegen.triton.traits.quant_dequant import quant_dequant_trait
from flagmega.errors import CodegenError
from flagmega.ir import DType, Node, TensorType
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.types.quantized_type import QuantizedTensorType

_DTYPES = {
    DType.FLOAT32: "tl.float32", DType.BFLOAT16: "tl.bfloat16", DType.FLOAT16: "tl.float16",
    DType.FLOAT8_E4M3FN: "tl.float8e4nv", DType.INT32: "tl.int32", DType.UINT8: "tl.uint8",
}
_BINARY = {"math.add": "+", "math.sub": "-", "math.mul": "*", "math.div": "/"}
_MATMUL = {"math.matmul", "nn.matmul"}
_PATTERNS = {"matmul_epilogue", "norm_quant", "elementwise_chain"}


@dataclass(frozen=True)
class EmittedKernel:
    source: str
    launch: KernelLaunch


@dataclass(frozen=True)
class TemplateRecipe:
    """Bind one selected implementation to a common kernel body."""

    body: str
    parameters: Mapping[str, object]
    header: str = ""
    requires_calls: bool = False

    def source(self) -> str:
        parameters = "".join(
            f"{{% set {name} = {value!r} %}}\n" for name, value in self.parameters.items()
        )
        include = f"{{% include {self.body!r} %}}\n"
        if self.requires_calls:
            include = "{% if render_calls is defined %}\n" + include + "{% endif %}\n"
        header = f"# flagmega-kernel: {self.header}\n" if self.header else ""
        return header + parameters + include


def native_call_recipe(
    family: str,
    variant: str,
    module: str,
    function: str = "",
    operands: tuple[str, ...] = (),
    *,
    prefix: str = "",
    alias: str = "",
    header: str = "",
    blank_after_call: bool = True,
    phases: Mapping[str, str] | None = None,
    phase_prefix: str = "phase_arguments",
    use_kernel_decorator: bool = False,
    needs_mesh: bool = False,
    guard: str = "",
    optional_operands: Mapping[str, str] | None = None,
    kwargs: Mapping[str, str] | None = None,
    kwargs_field: str = "",
) -> TemplateRecipe:
    """Emit the call ABI for a kernel whose body is already a Triton JIT function."""
    if not phases and not function:
        raise CodegenError(f"native_call recipe for {family}/{variant} requires either 'symbol' or 'phases'.")
    if kwargs:
        for key in kwargs:
            if not isinstance(key, str) or not key.isidentifier():
                raise CodegenError(f"native_call recipe kwarg key {key!r} must be a valid Python identifier.")
    full_module = (
        module
        if module.startswith("flagmega.")
        else f"flagmega.compiler.core.codegen.triton.kernels._shared.jit.{module}"
    )
    phase_entries = tuple(
        (phase, fn, fn if fn.startswith("_") else f"_{phase}_{fn}")
        for phase, fn in (phases or {}).items()
    )
    return TemplateRecipe(
        "families/templates/native_call.py.jinja",
        {
            "native_family": family,
            "native_variant": variant,
            "native_module": full_module,
            "native_name": function,
            "native_alias": alias or function,
            "native_operands": operands,
            "native_prefix": prefix,
            "native_header": header,
            "native_spacing": blank_after_call,
            "native_phases": phase_entries,
            "native_phase_names": tuple(phases.keys()) if phases else (),
            "native_phase_prefix": phase_prefix,
            "native_use_kernel_decorator": use_kernel_decorator,
            "native_needs_mesh": needs_mesh,
            "native_guard": guard,
            "native_optional_operands": tuple((optional_operands or {}).items()),
            "native_kwargs": tuple((kwargs or {}).items()),
            "native_kwargs_field": kwargs_field,
        },
    )


def _dtype(value_type) -> str:
    try:
        return _DTYPES[value_type.dtype]
    except (AttributeError, KeyError) as error:
        raise CodegenError(f"Unsupported Triton region dtype {value_type!r}.") from error


def _static_width(value_type) -> int:
    width = value_type.shape[-1].fixed_value
    if width is None or width < 1:
        raise CodegenError("Triton fused regions require a positive static feature extent.")
    return width


@dataclass(frozen=True)
class _Region:
    args: tuple[Node, ...]
    steps: tuple[Node, ...]
    output: Node
    geometry: tuple

    @classmethod
    def read(cls, node: Node) -> _Region:
        if node.op != "builtin.fused_region" or node.attrs["pattern"] not in _PATTERNS:
            raise CodegenError("Expected a supported builtin.fused_region.")
        body = node.attrs["region"]
        graph = body.module.node_map
        if len(body.region.outputs) != 1:
            raise CodegenError("Triton fused kernels require one output.")
        out = graph[body.region.outputs[0]]
        if not isinstance(out.type, (TensorType, QuantizedTensorType)) or out.type.rank not in (1, 2):
            raise CodegenError("Expected a rank-one or rank-two scalar tensor result.")
        args = tuple(graph[name] for name in body.region.parameters)
        steps = tuple(value for value in function_nodes(body.module, body.region)
                      if value.id not in body.region.parameters)
        return cls(args, steps, out, out.type.shape)


class _Source:
    def __init__(self, region: _Region):
        self.region = region
        self.lines: list[str] = []
        self.values: dict[str, str] = {}
        self.pointers = {arg.id: f"arg_{i}" for i, arg in enumerate(region.args)}
        self.imports = {"import triton", "import triton.language as tl"}
        self.helpers: dict[str, str] = {}
        self.width = _static_width(region.output.type)

    def add(self, *lines: str, indent: int = 1):
        self.lines.extend("    " * indent + line for line in lines)

    def emit_step(self, step: Node, expression: str):
        name = f"value_{len(self.values)}"
        self.add(f"{name} = ({expression}).to({_dtype(step.type)})")
        self.values[step.id] = name

    def load(self, value: Node, *, matrix: bool) -> str:
        kind = value.type
        if isinstance(kind, TensorType) and kind.rank == 0:
            index, live = "0", "True"
        elif isinstance(kind, TensorType) and kind.rank == 1:
            index, live = ("col", "live_col") if _static_width(kind) == self.width else ("0", "True")
            if _static_width(kind) not in (1, self.width):
                raise CodegenError("Unsupported fused-region broadcast extent.")
        elif isinstance(kind, TensorType) and kind.shape == self.region.geometry:
            row, col = ("row[:, None]", "col[None, :]") if matrix else ("row", "col")
            index, live = f"{row} * {self.width} + {col}", "live"
        else:
            raise CodegenError("Unsupported fused-region operand layout.")
        return f"tl.load({self.pointers[value.id]} + {index}, {live}, 0)"

    def load_inputs(self, *, matrix: bool, excluding=frozenset()):
        for value in self.region.args:
            if value.id not in excluding:
                self.emit_step(value, self.load(value, matrix=matrix))

    def elementwise(self, step: Node):
        args = tuple(self.values[name] for name in step.inputs)
        expression = _pointwise_expression(step, args)
        self.emit_step(step, expression)


def _pointwise_expression(step, args):
    op = step.op
    if op in _BINARY:
        return f"{args[0]} {_BINARY[op]} {args[1]}"
    if op == "math.silu":
        return epilogue.silu(args[0])
    if op == "math.gelu":
        return epilogue.gelu(args[0], approximate=step.attrs.get("approximate") == "tanh")
    if op == "math.sigmoid":
        return f"tl.sigmoid({args[0]})"
    if op == "tensors.cast":
        return args[0]
    raise CodegenError(f"Unsupported fused-region operation {op!r}.")


def _packed_weight(source: _Source, right: Node, width: int) -> str:
    weight = right.type
    if weight.layout.kind != "row_major":
        raise CodegenError("Triton dequantization requires row-major packed block storage.")
    try:
        trait = quant_dequant_trait(weight.encoding.name)
    except KeyError as error:
        raise CodegenError(f"No Triton dequantization trait for {weight.encoding.name!r}.") from error
    source.imports.update(trait.imports)
    source.helpers[trait.helper] = trait.definition()
    return trait.load(source.pointers[right.id], "col", "k", "live_col & live_k", width)


def _matrix_tiles(source, schedule, left, right, transpose_b, k_size):
    bm, bn, bk = schedule.block_m, schedule.block_n, schedule.block_k
    lhs, rhs = (source.pointers[value.id] for value in (left, right))
    source.add(
        f"row = tl.program_id(0) * {bm} + tl.arange(0, {bm})",
        f"col = tl.program_id(1) * {bn} + tl.arange(0, {bn})",
        "live_row = row < dim_tokens", f"live_col = col < {source.width}",
        "live = live_row[:, None] & live_col[None, :]",
        f"acc = tl.zeros(({bm}, {bn}), tl.float32)",
    )
    if schedule.algorithm == "mma_gemm":
        if isinstance(right.type, QuantizedTensorType) or min(bm, bn, bk) < 16:
            raise CodegenError("MMA synthesis requires dense operands and tiles of at least 16.")
        source.add(f"for start in tl.range(0, {k_size}, {bk}, num_stages={schedule.num_stages}):")
        index = f"col[None, :] * {k_size} + k[:, None]" if transpose_b else f"k[:, None] * {source.width} + col"
        source.add(
            f"k = start + tl.arange(0, {bk})",
            f"a = tl.load({lhs} + row[:, None] * {k_size} + k, live_row[:, None] & (k < {k_size}), 0)",
            f"b = tl.load({rhs} + {index}, (k[:, None] < {k_size}) & live_col, 0)",
            f"acc = {arch_primitives.mma('a', 'b', 'acc')}", indent=2,
        )
    else:
        source.add(f"for start in range(0, {k_size}, {bk}):")
        source.add(f"for offset in tl.static_range({bk}):", indent=2)
        source.add("k = start + offset", f"live_k = k < {k_size}", indent=3)
        index = f"col * {k_size} + k" if transpose_b else f"k * {source.width} + col"
        weight = (
            _packed_weight(source, right, k_size) if isinstance(right.type, QuantizedTensorType)
            else f"tl.load({rhs} + {index}, live_col & live_k, 0)"
        )
        source.add(
            f"a = tl.load({lhs} + row * {k_size} + k, live_row & live_k, 0).to(tl.float32)",
            f"b = {weight}.to(tl.float32)",
            "acc = tl.where(live_k, acc + a[:, None] * b[None, :], acc)", indent=3,
        )
    return (GridAxis("dim_tokens", bm), GridAxis(source.width, bn))


def _matmul(source: _Source, schedule: ScheduleConfig, contract: str) -> tuple[GridAxis, ...]:
    core, *tail = source.region.steps
    graph = {arg.id: arg for arg in source.region.args}
    if (core.op not in _MATMUL or core.attrs.get("transpose_a") or core.attrs.get("round_product")
            or core.attrs.get("reduction_order", "relaxed") != "relaxed" or not set(core.inputs) <= graph.keys()):
        raise CodegenError("Unsupported fused matmul operand or reduction contract.")
    left, right = (graph[arg] for arg in core.inputs)
    transpose_b = core.attrs.get("transpose_b", False)
    if not isinstance(left.type, TensorType) or isinstance(right.type, QuantizedTensorType) and (
        not transpose_b or contract == "ggml_ordered"
    ):
        raise CodegenError("The requested packed reduction order has no fused Triton skeleton.")
    grid = _matrix_tiles(source, schedule, left, right, transpose_b, _static_width(left.type))
    tail_inputs = {operand for step in tail for operand in step.inputs}
    source.load_inputs(matrix=True, excluding=set(core.inputs) - tail_inputs)
    source.emit_step(core, "acc")
    for step in tail:
        source.elementwise(step)
    value = source.values[source.region.output.id]
    source.add(f"tl.store(output + row[:, None] * {source.width} + col, {value}, live)")
    return grid


def _store_q8(source: _Source, step: Node, tile: int):
    kind = step.type
    if not isinstance(kind, QuantizedTensorType) or kind.encoding.name != "q8_1":
        raise CodegenError("Fused requantization requires Q8_1 output.")
    row_groups = (source.width + 31) // 32
    source.add(*epilogue.requant(source.values[step.inputs[0]], tile))
    source.add(
        f"group = tl.arange(0, {tile // 32})",
        f"record = output + (row * {row_groups} + group) * 36",
        f"live_group = (row < dim_tokens) & (group < {row_groups})",
        "tl.store(record.to(tl.pointer_type(tl.float16)), scale.to(tl.float16), live_group)",
        "total = tl.sum(codes.to(tl.int32), axis=1).to(tl.float32) * scale",
        "tl.store((record + 2).to(tl.pointer_type(tl.float16)), total.to(tl.float16), live_group)",
        "lane = tl.arange(0, 32)",
        "tl.store((record[:, None] + 4 + lane).to(tl.pointer_type(tl.int8)), codes, live_group[:, None])",
    )


def _rows(source: _Source, schedule: ScheduleConfig, pattern: str) -> tuple[GridAxis, ...]:
    full_row = pattern == "norm_quant"
    tile = max(32, 1 << (source.width - 1).bit_length()) if full_row else schedule.block_n
    source.add("row = tl.program_id(0)",
               f"col = tl.program_id(1) * {tile} + tl.arange(0, {tile})",
               f"live_col = col < {source.width}", "live = (row < dim_tokens) & live_col")
    source.load_inputs(matrix=False)
    for step in source.region.steps:
        if step.op == "nn.rms_norm" and full_row:
            if step.attrs.get("compute_profile", "default") != "default":
                raise CodegenError("The requested RMSNorm compute profile has no fused Triton prologue.")
            x, weight = (source.values[arg] for arg in step.inputs)
            source.emit_step(step, prologue.rms_norm(
                x, weight, source.width, step.attrs["epsilon"], _dtype(step.type),
                mask="live_col", bias=step.attrs.get("weight_bias", 1.0),
            ))
        elif step is source.region.output and step.op == "tensors.quantize" and full_row:
            _store_q8(source, step, tile)
        else:
            source.elementwise(step)
    output = source.region.output
    if not isinstance(output.type, QuantizedTensorType):
        source.add(f"tl.store(output + row * {source.width} + col, {source.values[output.id]}, live)")
    return (GridAxis("dim_tokens"), GridAxis(source.width, tile))


def synthesize_fused_region(node: Node, schedule: ScheduleConfig, *, name: str = "fused_kernel") -> EmittedKernel:
    """Emit a standalone kernel and its launch ABI for supported closed SSA regions."""
    if not name.isidentifier() or keyword.iskeyword(name):
        raise CodegenError("Invalid Triton kernel symbol.")
    region = _Region.read(node)
    pattern, contract = node.attrs["pattern"], node.attrs["rounding_contract"]
    fidelity = NumericalFidelity.for_rounding(contract)
    if pattern != "matmul_epilogue":
        fidelity = NumericalFidelity()
    if (not fidelity.accepts(schedule.fidelity) or schedule.split_k != 1
            or schedule.use_tma or schedule.use_pdl or schedule.persistent):
        raise CodegenError("The selected schedule needs a different kernel skeleton.")
    if any(type(tile) is not int or tile < 1 or tile & (tile - 1)
           for tile in (schedule.block_m, schedule.block_n, schedule.block_k)):
        raise CodegenError("Triton tile extents must be powers of two.")
    source = _Source(region)
    grid = _matmul(source, schedule, contract) if pattern == "matmul_epilogue" else _rows(source, schedule, pattern)
    arguments = (*source.pointers.values(), "output", "dim_tokens")
    code = "\n".join((*sorted(source.imports), "", *source.helpers.values(), "@triton.jit",
                     f"def {name}({', '.join(arguments)}):", *source.lines, ""))
    launch = KernelLaunch(name, arguments, grid, schedule.num_warps, schedule.num_stages, enable_fp_fusion=False)
    return EmittedKernel(code, launch)
