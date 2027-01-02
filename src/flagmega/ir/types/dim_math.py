# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Serializable integer dimension expressions with SymPy-backed simplification.

The public tree is owned by FlagMega and remains stable in Python IR dumps.
SymPy is used only to canonicalize supported integer algebra and to prove
equivalence; no SymPy object is serialized into compiler checkpoints.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from functools import lru_cache, reduce
from operator import mul
from typing import TYPE_CHECKING, overload

from flagmega.errors import IRSchemaError
from flagmega.ir.types.dim_expr import (
    UNKNOWN_DIM,
    DimConst,
    Dimension,
    DimensionLike,
    DimExpr,
    DimVar,
    UnknownDim,
    dim,
    dim_expr,
    dim_mod,
    dim_mul,
    floor_div,
)

if TYPE_CHECKING:
    from flagmega.ir.types.quantized_type import QuantizedTensorType


def simplify_dim(value: DimensionLike) -> Dimension:
    value = dim(value)
    if not isinstance(value, DimExpr):
        return value
    operands = tuple(simplify_dim(operand) for operand in value.operands)
    return dim_expr(value.op, *operands)


def evaluate_dim(value: DimensionLike, bindings: Mapping[str, int]) -> int:
    value = dim(value)
    if isinstance(value, DimConst):
        return value.fixed
    if isinstance(value, DimVar):
        return _evaluate_dimension_variable(value, bindings)
    if isinstance(value, UnknownDim):
        raise IRSchemaError("An unknown dimension cannot be evaluated.")
    values = tuple(evaluate_dim(operand, bindings) for operand in value.operands)
    if value.op == "add":
        return sum(values)
    if value.op == "mul":
        return reduce(mul, values, 1)
    if value.op == "floor_div":
        return values[0] // values[1]
    if value.op == "ceil_div":
        return -(-values[0] // values[1])
    if value.op == "mod":
        return values[0] % values[1]
    if value.op == "pow":
        return values[0] ** values[1]
    if value.op == "min":
        return min(values)
    if value.op == "max":
        return max(values)
    if value.op == "abs":
        return abs(values[0])
    if value.op == "clamp":
        return min(max(values[0], values[1]), values[2])
    if value.op == "positive":
        return values[0] if values[0] >= 0 else values[0] + values[1]
    if value.op.startswith("select_"):
        return values[2] if _compare_values(value.op, values[0], values[1]) else values[3]
    raise IRSchemaError(f"Cannot evaluate dimension op {value.op!r}.")


def iter_dim_vars(value: Dimension | QuantizedTensorType) -> Iterator[DimVar]:
    if not isinstance(value, Dimension):
        for dimension in value.shape:
            yield from iter_dim_vars(dimension)
    elif isinstance(value, DimVar):
        yield value
    elif isinstance(value, DimExpr):
        for operand in value.operands:
            yield from iter_dim_vars(operand)


def dim_variable_bounds(variables: Iterable[DimVar]) -> dict[str, tuple[int | None, int | None]]:
    """Intersect the constraints carried by occurrences of each symbol."""
    result = {}
    for variable in variables:
        previous_min, previous_max = result.get(variable.symbol, (None, None))
        minimum = max((x for x in (previous_min, variable.minimum) if x is not None), default=None)
        maximum = min((x for x in (previous_max, variable.maximum) if x is not None), default=None)
        if minimum is not None and maximum is not None and minimum > maximum:
            raise IRSchemaError(f"Dimension {variable.symbol!r} has conflicting bounds.")
        result[variable.symbol] = minimum, maximum
    return result


def _evaluate_dimension_variable(value, bindings):
    if value.symbol not in bindings:
        raise IRSchemaError(f"No runtime binding was supplied for dimension {value.symbol!r}.")
    result = int(bindings[value.symbol])
    if value.minimum is not None and result < value.minimum:
        raise IRSchemaError(f"Dimension {value.symbol!r} value {result} is below {value.minimum}.")
    if value.maximum is not None and result > value.maximum:
        raise IRSchemaError(f"Dimension {value.symbol!r} value {result} exceeds {value.maximum}.")
    return result


@overload
def substitute_dim(value: DimensionLike, bindings: Mapping[str, int | Dimension]) -> Dimension: ...


@overload
def substitute_dim(
    value: QuantizedTensorType, bindings: Mapping[str, int | Dimension]
) -> QuantizedTensorType: ...


def substitute_dim(
    value: DimensionLike | QuantizedTensorType, bindings: Mapping[str, int | Dimension]
) -> Dimension | QuantizedTensorType:
    if not isinstance(value, (Dimension, int, str)):
        return replace(value, shape=tuple(substitute_dim(item, bindings) for item in value.shape))
    value = dim(value)
    if isinstance(value, DimVar) and value.symbol in bindings:
        return dim(bindings[value.symbol])
    if isinstance(value, DimExpr):
        return dim_expr(value.op, *(substitute_dim(operand, bindings) for operand in value.operands))
    return value


def equivalent_dim(lhs: DimensionLike, rhs: DimensionLike) -> bool:
    from flagmega.ir.types.dim_expr import _to_sympy

    lhs_value = simplify_dim(lhs)
    rhs_value = simplify_dim(rhs)
    if lhs_value == rhs_value:
        return True
    if lhs_value.is_unknown or rhs_value.is_unknown:
        return False
    try:
        sympy, lhs_expr, _ = _to_sympy(lhs_value)
        _, rhs_expr, _ = _to_sympy(rhs_value)
        return sympy.simplify(lhs_expr - rhs_expr) == 0
    except (ImportError, TypeError, ValueError):
        return False


def try_div_exactly(value: DimensionLike, divisor: DimensionLike) -> Dimension | None:
    divisor = dim(divisor)
    if isinstance(divisor, DimConst) and divisor.fixed <= 0:
        raise IRSchemaError("Exact dimension divisor must be positive.")
    value = simplify_dim(value)
    if isinstance(divisor, DimConst) and isinstance(value, DimExpr) and value.op == "mul":
        # The local simplifier combines fixed factors. Cancel them without
        # requiring a symbolic algebra package or assumptions about the other factors.
        factors = tuple(factor for factor in value.operands if not isinstance(factor, DimConst))
        constant = next((factor.fixed for factor in value.operands if isinstance(factor, DimConst)), 1)
        quotient, remainder = divmod(constant, divisor.fixed)
        if remainder == 0:
            return dim_mul(*factors, quotient)
    remainder = dim_mod(value, divisor)
    if isinstance(remainder, DimConst) and remainder.fixed == 0:
        return floor_div(value, divisor)
    quotient = floor_div(value, divisor)
    return quotient if equivalent_dim(quotient * divisor, value) else None


def _validate_expression(op: str, operands: tuple[Dimension, ...]) -> None:
    arities = {
        "floor_div": 2,
        "ceil_div": 2,
        "mod": 2,
        "pow": 2,
        "abs": 1,
        "clamp": 3,
        "positive": 2,
        "select_eq": 4,
        "select_ne": 4,
        "select_lt": 4,
        "select_le": 4,
        "select_gt": 4,
        "select_ge": 4,
    }
    if op in {"add", "mul", "min", "max"} and not operands:
        raise IRSchemaError(f"Dimension {op} requires at least one operand.")
    if op in arities and len(operands) != arities[op]:
        raise IRSchemaError(f"Dimension {op} requires {arities[op]} operands, got {len(operands)}.")
    if op not in {
        "add", "mul", "floor_div", "ceil_div", "mod", "pow", "min", "max", "abs", "clamp",
        "positive", "select_eq", "select_ne", "select_lt", "select_le", "select_gt", "select_ge",
    }:
        raise IRSchemaError(f"Unsupported dimension expression op {op!r}.")
    if op in {"floor_div", "ceil_div", "mod"} and isinstance(operands[1], DimConst) and operands[1].fixed == 0:
        raise IRSchemaError(f"Dimension {op} denominator cannot be zero.")
    if op == "pow" and (not isinstance(operands[1], DimConst) or operands[1].fixed < 0):
        raise IRSchemaError("Dimension power currently requires a non-negative fixed exponent.")


def _simplify_local(op: str, operands: tuple[Dimension, ...]) -> Dimension:
    if op == "mul" and any(isinstance(value, DimConst) and value.fixed == 0 for value in operands):
        return DimConst(0)
    if any(value.is_unknown for value in operands):
        return UNKNOWN_DIM
    if all(isinstance(value, DimConst) for value in operands):
        return DimConst(evaluate_dim(DimExpr(op, operands), {}))
    if op in {"add", "mul"}:
        return _simplify_sum_or_product(op, operands)
    if op in {"min", "max"}:
        unique = tuple(dict.fromkeys(operands))
        if len(unique) == 1:
            return unique[0]
        return DimExpr(op, unique)
    if op == "pow" and isinstance(operands[1], DimConst):
        if operands[1].fixed == 0:
            return DimConst(1)
        if operands[1].fixed == 1:
            return operands[0]
    if op in {"floor_div", "ceil_div"} and operands[1] == DimConst(1):
        return operands[0]
    if op == "mod" and operands[1] == DimConst(1):
        return DimConst(0)
    if op == "abs":
        minimum, _ = _bounds(operands[0])
        if minimum is not None and minimum >= 0:
            return operands[0]
    if op == "clamp" and operands[1] == operands[2]:
        return operands[1]
    if op == "positive":
        minimum, _ = _bounds(operands[0])
        if minimum is not None and minimum >= 0:
            return operands[0]
    if op.startswith("select_"):
        return _simplify_dimension_select(operands, op)
    return DimExpr(op, operands)


def _simplify_dimension_select(operands, op):
    if operands[2] == operands[3]:
        return operands[2]
    condition = _prove_comparison(op, operands[0], operands[1])
    if condition is not None:
        return operands[2] if condition else operands[3]
    return DimExpr(op, operands)


def _simplify_sum_or_product(op, operands):
    flattened: list[Dimension] = []
    identity = 0 if op == "add" else 1
    constant = identity
    for operand in operands:
        nested = operand.operands if isinstance(operand, DimExpr) and operand.op == op else (operand,)
        for value in nested:
            if isinstance(value, DimConst):
                constant = constant + value.fixed if op == "add" else constant * value.fixed
            else:
                flattened.append(value)
    if constant != identity or not flattened:
        flattened.append(DimConst(constant))
    flattened = [value for value in flattened if not (isinstance(value, DimConst) and value.fixed == identity)]
    if not flattened:
        return DimConst(identity)
    if len(flattened) == 1:
        return flattened[0]
    return DimExpr(op, tuple(flattened))


@lru_cache(maxsize=4096)
def _simplify_sympy(value: DimExpr) -> Dimension:
    from flagmega.ir.types.dim_expr import _to_sympy

    """Canonicalize an immutable expression once per compiler process.

    Codegen derives the same local-shard coordinate expressions for every
    occurrence of a physical buffer in call ABI, schedule, and runtime-binding
    analyses. SymPy simplification is pure but comparatively expensive, so a
    bounded structural cache prevents those consumers from paying for the same
    proof repeatedly without making SymPy objects part of serialized IR.
    """

    try:
        sympy, expression, variables = _to_sympy(value)
        simplified = sympy.simplify(expression)
        return _from_sympy(sympy, simplified, variables)
    except (ImportError, TypeError, ValueError, NotImplementedError):
        return value


def _to_sympy_operation(current, sympy, values):
    if current.op == "add":
        return sympy.Add(*values)
    if current.op == "mul":
        return sympy.Mul(*values)
    if current.op == "floor_div":
        return sympy.floor(values[0] / values[1])
    if current.op == "ceil_div":
        return sympy.ceiling(values[0] / values[1])
    if current.op == "mod":
        return sympy.Mod(values[0], values[1])
    if current.op == "pow":
        return sympy.Pow(values[0], values[1])
    if current.op == "min":
        return sympy.Min(*values)
    if current.op == "max":
        return sympy.Max(*values)
    if current.op == "abs":
        return sympy.Abs(values[0])
    if current.op == "clamp":
        return sympy.Min(sympy.Max(values[0], values[1]), values[2])
    if current.op == "positive":
        return sympy.Piecewise((values[0], values[0] >= 0), (values[0] + values[1], True))
    if current.op.startswith("select_"):
        comparison = {
            "select_eq": sympy.Eq,
            "select_ne": sympy.Ne,
            "select_lt": sympy.Lt,
            "select_le": sympy.Le,
            "select_gt": sympy.Gt,
            "select_ge": sympy.Ge,
        }[current.op](values[0], values[1])
        return sympy.Piecewise((values[2], comparison), (values[3], True))
    raise NotImplementedError(current.op)


def _from_sympy(sympy, value, variables: Mapping[str, DimVar]) -> Dimension:
    if value.is_Integer:
        return DimConst(int(value))
    if value.is_Symbol:
        return variables.get(str(value), DimVar(str(value)))
    if value.func == sympy.Add:
        return _simplify_local("add", tuple(_from_sympy(sympy, item, variables) for item in value.args))
    if value.func == sympy.Mul:
        return _simplify_local("mul", tuple(_from_sympy(sympy, item, variables) for item in value.args))
    if value.func == sympy.Pow:
        return _simplify_local("pow", tuple(_from_sympy(sympy, item, variables) for item in value.args))
    if value.func == sympy.floor:
        numerator, denominator = sympy.fraction(value.args[0])
        return DimExpr(
            "floor_div", (_from_sympy(sympy, numerator, variables), _from_sympy(sympy, denominator, variables))
        )
    if value.func == sympy.ceiling:
        numerator, denominator = sympy.fraction(value.args[0])
        return DimExpr(
            "ceil_div", (_from_sympy(sympy, numerator, variables), _from_sympy(sympy, denominator, variables))
        )
    if value.func == sympy.Mod:
        return DimExpr("mod", tuple(_from_sympy(sympy, item, variables) for item in value.args))
    if value.func == sympy.Min:
        return DimExpr("min", tuple(_from_sympy(sympy, item, variables) for item in value.args))
    if value.func == sympy.Max:
        return DimExpr("max", tuple(_from_sympy(sympy, item, variables) for item in value.args))
    if value.func == sympy.Abs:
        return DimExpr("abs", (_from_sympy(sympy, value.args[0], variables),))
    raise NotImplementedError(f"Unsupported simplified SymPy dimension {value!r}.")


def _bounds(value: Dimension) -> tuple[int | None, int | None]:
    if isinstance(value, DimConst):
        return value.fixed, value.fixed
    if isinstance(value, DimVar):
        return value.lower_bound, value.upper_bound
    if isinstance(value, UnknownDim):
        return None, None
    bounds = tuple(_bounds(operand) for operand in value.operands)
    if value.op == "add":
        return _sum_bound(item[0] for item in bounds), _sum_bound(item[1] for item in bounds)
    if value.op == "mul" and all(low is not None and high is not None for low, high in bounds):
        minimum, maximum = 1, 1
        for low, high in bounds:
            candidates = (minimum * low, minimum * high, maximum * low, maximum * high)  # type: ignore[operator]
            minimum, maximum = min(candidates), max(candidates)
        return minimum, maximum
    if value.op == "mod" and isinstance(value.operands[1], DimConst) and value.operands[1].fixed > 0:
        return 0, value.operands[1].fixed - 1
    if value.op in {"floor_div", "ceil_div"}:
        low, high = bounds[0]
        denominator = value.operands[1]
        if isinstance(denominator, DimConst) and denominator.fixed > 0:
            operation = (lambda item: item // denominator.fixed) if value.op == "floor_div" else (
                lambda item: -(-item // denominator.fixed))
            return None if low is None else operation(low), None if high is None else operation(high)
    if value.op == "abs":
        low, high = bounds[0]
        if low is not None and high is not None:
            candidates = (abs(low), abs(high), 0 if low <= 0 <= high else min(abs(low), abs(high)))
            return min(candidates), max(candidates)
        return 0, None
    if value.op in {"min", "max"}:
        lows = [item[0] for item in bounds]
        highs = [item[1] for item in bounds]
        function = min if value.op == "min" else max
        return (
            None if any(item is None for item in lows) else function(lows),
            None if any(item is None for item in highs) else function(highs),
        )
    if value.op == "clamp":
        (_, _), (minimum_low, _), (maximum_low, maximum_high) = bounds
        return _optional_min(minimum_low, maximum_low), maximum_high
    if value.op == "positive":
        low, high = bounds[0]
        extent_low, extent_high = bounds[1]
        if low is not None and low >= 0:
            return low, high
        adjusted_low = _sum_bound((low, extent_low))
        adjusted_high = _sum_bound((-1 if high is None else min(-1, high), extent_high))
        if high is not None and high < 0:
            return adjusted_low, adjusted_high
        return _optional_min(0, adjusted_low), _optional_max(high, adjusted_high)
    if value.op.startswith("select_"):
        true_low, true_high = bounds[2]
        false_low, false_high = bounds[3]
        return _optional_min(true_low, false_low), _optional_max(true_high, false_high)
    return None, None


def _sum_bound(values: Iterable[int | None]) -> int | None:
    values = tuple(values)
    return None if any(value is None for value in values) else sum(values)  # type: ignore[arg-type]


def _optional_int(value: object) -> int | None:
    return None if value is None else int(value)


def _compare_values(op: str, lhs: int, rhs: int) -> bool:
    return {
        "select_eq": lhs == rhs,
        "select_ne": lhs != rhs,
        "select_lt": lhs < rhs,
        "select_le": lhs <= rhs,
        "select_gt": lhs > rhs,
        "select_ge": lhs >= rhs,
    }[op]


def _prove_comparison(op: str, lhs: Dimension, rhs: Dimension) -> bool | None:
    if lhs == rhs:
        return op in {"select_eq", "select_le", "select_ge"}
    if isinstance(lhs, DimConst) and isinstance(rhs, DimConst):
        return _compare_values(op, lhs.fixed, rhs.fixed)
    lhs_low, lhs_high = _bounds(lhs)
    rhs_low, rhs_high = _bounds(rhs)
    if op == "select_eq":
        if lhs_high is not None and rhs_low is not None and lhs_high < rhs_low:
            return False
        if rhs_high is not None and lhs_low is not None and rhs_high < lhs_low:
            return False
    if op == "select_ne":
        equal = _prove_comparison("select_eq", lhs, rhs)
        return None if equal is None else not equal
    proofs = {
        "select_lt": (
            lhs_high is not None and rhs_low is not None and lhs_high < rhs_low,
            lhs_low is not None and rhs_high is not None and lhs_low >= rhs_high,
        ),
        "select_le": (
            lhs_high is not None and rhs_low is not None and lhs_high <= rhs_low,
            lhs_low is not None and rhs_high is not None and lhs_low > rhs_high,
        ),
        "select_gt": (
            lhs_low is not None and rhs_high is not None and lhs_low > rhs_high,
            lhs_high is not None and rhs_low is not None and lhs_high <= rhs_low,
        ),
        "select_ge": (
            lhs_low is not None and rhs_high is not None and lhs_low >= rhs_high,
            lhs_high is not None and rhs_low is not None and lhs_high < rhs_low,
        ),
    }
    if op in proofs:
        proven_true, proven_false = proofs[op]
        return True if proven_true else False if proven_false else None
    return None


def _optional_min(lhs: int | None, rhs: int | None) -> int | None:
    return None if lhs is None or rhs is None else min(lhs, rhs)


def _optional_max(lhs: int | None, rhs: int | None) -> int | None:
    return None if lhs is None or rhs is None else max(lhs, rhs)
