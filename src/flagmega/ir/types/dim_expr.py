# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Serializable integer dimension expressions with SymPy-backed simplification.

The public tree is owned by FlagMega and remains stable in Python IR dumps.
SymPy is used only to canonicalize supported integer algebra and to prove
equivalence; no SymPy object is serialized into compiler checkpoints.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any

from flagmega.errors import IRSchemaError


class DimensionKind(str, Enum):
    FIXED = "fixed"
    DYNAMIC = "dynamic"
    UNKNOWN = "unknown"


class DimCompareOp(str, Enum):
    EQUAL = "equal"
    NOT_EQUAL = "not_equal"
    LESS_THAN = "less_than"
    LESS_OR_EQUAL = "less_or_equal"
    GREATER_THAN = "greater_than"
    GREATER_OR_EQUAL = "greater_or_equal"


class Dimension:
    """Base class for fixed, dynamic, unknown and calculated dimensions."""

    @property
    def kind(self) -> DimensionKind:
        raise NotImplementedError

    @property
    def value(self) -> int | None:
        return None

    @property
    def name(self) -> str | None:
        return None

    @property
    def minimum(self) -> int | None:
        return _bounds(self)[0]

    @property
    def maximum(self) -> int | None:
        return _bounds(self)[1]

    @property
    def is_fixed(self) -> bool:
        return self.kind == DimensionKind.FIXED

    @property
    def is_dynamic(self) -> bool:
        return self.kind == DimensionKind.DYNAMIC

    @property
    def is_unknown(self) -> bool:
        return self.kind == DimensionKind.UNKNOWN

    @property
    def fixed_value(self) -> int:
        if self.value is None:
            raise IRSchemaError(f"Dimension {self} is not fixed.")
        return self.value

    def simplify(self) -> Dimension:
        return simplify_dim(self)

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        return evaluate_dim(self, bindings)

    def substitute(self, bindings: Mapping[str, int | Dimension]) -> Dimension:
        return substitute_dim(self, bindings)

    def equivalent(self, other: int | str | Dimension) -> bool:
        return equivalent_dim(self, dim(other))

    def to_data(self) -> dict[str, object]:
        raise NotImplementedError

    @staticmethod
    def from_data(data: Mapping[str, Any]) -> Dimension:
        kind = data.get("kind")
        if kind == "fixed":
            return DimConst(int(data["value"]))
        if kind in {"symbolic", "variable"}:
            return DimVar(
                str(data["name"]),
                _optional_int(data.get("minimum")),
                _optional_int(data.get("maximum")),
            )
        if kind == "unknown":
            return UNKNOWN_DIM
        if kind == "expr":
            return dim_expr(
                str(data["op"]),
                *(Dimension.from_data(value) for value in data.get("operands", ())),
            )
        raise IRSchemaError(f"Unknown dimension kind {kind!r}.")

    def __add__(self, other: int | str | Dimension) -> Dimension:
        return dim_expr("add", self, dim(other))

    def __radd__(self, other: int | str | Dimension) -> Dimension:
        return dim(other) + self

    def __sub__(self, other: int | str | Dimension) -> Dimension:
        return dim_expr("add", self, -dim(other))

    def __rsub__(self, other: int | str | Dimension) -> Dimension:
        return dim(other) - self

    def __mul__(self, other: int | str | Dimension) -> Dimension:
        return dim_expr("mul", self, dim(other))

    def __rmul__(self, other: int | str | Dimension) -> Dimension:
        return dim(other) * self

    def __floordiv__(self, other: int | str | Dimension) -> Dimension:
        return floor_div(self, other)

    def __rfloordiv__(self, other: int | str | Dimension) -> Dimension:
        return floor_div(other, self)

    def __truediv__(self, other: int | str | Dimension) -> Dimension:
        return floor_div(self, other)

    def __rtruediv__(self, other: int | str | Dimension) -> Dimension:
        return floor_div(other, self)

    def __mod__(self, other: int | str | Dimension) -> Dimension:
        return dim_mod(self, other)

    def __rmod__(self, other: int | str | Dimension) -> Dimension:
        return dim_mod(other, self)

    def __pow__(self, power: int) -> Dimension:
        return dim_pow(self, power)

    def __neg__(self) -> Dimension:
        return dim_expr("mul", DimConst(-1), self)


@dataclass(frozen=True)
class DimConst(Dimension):
    fixed: int

    def __post_init__(self) -> None:
        if isinstance(self.fixed, bool):
            raise IRSchemaError("Boolean is not a valid dimension constant.")
        object.__setattr__(self, "fixed", int(self.fixed))

    @property
    def kind(self) -> DimensionKind:
        return DimensionKind.FIXED

    @property
    def value(self) -> int:
        return self.fixed

    @property
    def minimum(self) -> int:
        return self.fixed

    @property
    def maximum(self) -> int:
        return self.fixed

    def to_data(self) -> dict[str, object]:
        return {"kind": "fixed", "value": self.fixed}

    def __str__(self) -> str:
        return str(self.fixed)


@dataclass(frozen=True)
class DimVar(Dimension):
    symbol: str
    lower_bound: int | None = None
    upper_bound: int | None = None

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.isidentifier():
            raise IRSchemaError(f"Dimension variable requires an identifier name, got {self.symbol!r}.")
        if self.lower_bound is not None and self.upper_bound is not None and self.lower_bound > self.upper_bound:
            raise IRSchemaError("A dimension variable minimum cannot exceed its maximum.")

    @property
    def kind(self) -> DimensionKind:
        return DimensionKind.DYNAMIC

    @property
    def name(self) -> str:
        return self.symbol

    @property
    def minimum(self) -> int | None:
        return self.lower_bound

    @property
    def maximum(self) -> int | None:
        return self.upper_bound

    def to_data(self) -> dict[str, object]:
        return {
            # Keep the v1 spelling so existing editable checkpoints retain
            # their semantic hash. ``from_data`` also accepts ``variable``.
            "kind": "symbolic",
            "name": self.symbol,
            "minimum": self.lower_bound,
            "maximum": self.upper_bound,
        }

    def __str__(self) -> str:
        return self.symbol


@dataclass(frozen=True)
class UnknownDim(Dimension):
    @property
    def kind(self) -> DimensionKind:
        return DimensionKind.UNKNOWN

    def to_data(self) -> dict[str, object]:
        return {"kind": "unknown"}

    def __str__(self) -> str:
        return "?"


UNKNOWN_DIM = UnknownDim()


@dataclass(frozen=True)
class DimExpr(Dimension):
    op: str
    operands: tuple[Dimension, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "operands", tuple(dim(value) for value in self.operands))
        _validate_expression(self.op, self.operands)

    @property
    def kind(self) -> DimensionKind:
        return DimensionKind.DYNAMIC

    def to_data(self) -> dict[str, object]:
        return {
            "kind": "expr",
            "op": self.op,
            "operands": [operand.to_data() for operand in self.operands],
        }

    def __str__(self) -> str:
        if self.op == "add":
            return "(" + " + ".join(map(str, self.operands)) + ")"
        if self.op == "mul":
            return "(" + " * ".join(map(str, self.operands)) + ")"
        if self.op in {"floor_div", "ceil_div", "mod", "pow"}:
            symbol = {"floor_div": "//", "ceil_div": "ceil_div", "mod": "%", "pow": "**"}[self.op]
            return f"({self.operands[0]} {symbol} {self.operands[1]})"
        if self.op.startswith("select_"):
            symbol = {
                "select_eq": "==",
                "select_ne": "!=",
                "select_lt": "<",
                "select_le": "<=",
                "select_gt": ">",
                "select_ge": ">=",
            }[self.op]
            value, expected, true_value, false_value = self.operands
            return f"({value} {symbol} {expected} ? {true_value} : {false_value})"
        if self.op == "positive":
            return f"positive({self.operands[0]}, {self.operands[1]})"
        return f"{self.op}({', '.join(map(str, self.operands))})"


DimensionLike = int | str | Dimension


def dim_lower_bound(dim: Dimension) -> int | None:
    """Return the proven minimum extent, if any."""
    return dim.fixed_value if dim.is_fixed else dim.minimum


def dim_upper_bound(dim: Dimension) -> int | None:
    """Return the proven maximum extent, if any."""
    return dim.fixed_value if dim.is_fixed else dim.maximum


def is_bounded_rows(dim: Dimension, *, min_rows: int = 1, max_rows: int | None = None) -> bool:
    """Check that every possible row count is in the requested interval."""
    lower, upper = dim_lower_bound(dim), dim_upper_bound(dim)
    return lower is not None and lower >= min_rows and (max_rows is None or upper is not None and upper <= max_rows)


def dim(value: DimensionLike, minimum: int | None = None, maximum: int | None = None) -> Dimension:
    if isinstance(value, Dimension):
        if minimum is not None or maximum is not None:
            raise TypeError("Bounds can only be supplied when constructing a named dimension variable.")
        return value
    if isinstance(value, bool):
        raise IRSchemaError("Boolean is not a valid dimension.")
    if isinstance(value, int):
        if minimum is not None or maximum is not None:
            raise TypeError("Fixed dimensions do not accept symbolic bounds.")
        return DimConst(value)
    return DimVar(str(value), minimum, maximum)


def unknown_dim() -> UnknownDim:
    return UNKNOWN_DIM


@lru_cache(maxsize=16384)
def _dim_expr_cached(op: str, values: tuple[Dimension, ...]) -> Dimension:
    """Validate and canonicalize one already-normalized expression.

    Validation and structural simplification are pure functions of the operator
    and its immutable operands, and distributed-type analyses re-derive the same
    coordinate arithmetic for every owner of every candidate: on the 45-layer
    profiled graph `dim_expr` is called 1,547,681 times for 4,960 distinct
    expressions, a 99.7% repeat rate. `_simplify_sympy` already caches its own
    (much smaller) share, so without this the repeats pay for validation and
    `_simplify_local` every time.
    """

    _validate_expression(op, values)
    simplified = _simplify_local(op, values)
    if isinstance(simplified, DimExpr):
        simplified = _simplify_sympy(simplified)
    if isinstance(simplified, (DimExpr, DimVar)):
        low, high = _bounds(simplified)
        if low is not None and high is not None and low == high:
            return DimConst(low)
    return simplified


def dim_expr(op: str, *operands: DimensionLike) -> Dimension:
    return _dim_expr_cached(op, tuple(dim(value) for value in operands))


def dim_add(*operands: DimensionLike) -> Dimension:
    return dim_expr("add", *operands)


def dim_mul(*operands: DimensionLike) -> Dimension:
    return dim_expr("mul", *operands)


def floor_div(lhs: DimensionLike, rhs: DimensionLike) -> Dimension:
    return dim_expr("floor_div", lhs, rhs)


def ceil_div(lhs: DimensionLike, rhs: DimensionLike) -> Dimension:
    return dim_expr("ceil_div", lhs, rhs)


def dim_mod(lhs: DimensionLike, rhs: DimensionLike) -> Dimension:
    return dim_expr("mod", lhs, rhs)


def dim_pow(value: DimensionLike, power: int) -> Dimension:
    if isinstance(power, bool) or not isinstance(power, int):
        raise IRSchemaError("Dimension power must be an integer.")
    return dim_expr("pow", value, power)


def dim_min(*operands: DimensionLike) -> Dimension:
    return dim_expr("min", *operands)


def dim_max(*operands: DimensionLike) -> Dimension:
    return dim_expr("max", *operands)


def dim_abs(value: DimensionLike) -> Dimension:
    return dim_expr("abs", value)


def dim_clamp(value: DimensionLike, minimum: DimensionLike, maximum: DimensionLike) -> Dimension:
    return dim_expr("clamp", value, minimum, maximum)


def dim_select(
    value: DimensionLike,
    expected: DimensionLike,
    true_value: DimensionLike,
    false_value: DimensionLike,
    compare: DimCompareOp | str = DimCompareOp.EQUAL,
) -> Dimension:
    comparison = DimCompareOp(compare)
    op = {
        DimCompareOp.EQUAL: "select_eq",
        DimCompareOp.NOT_EQUAL: "select_ne",
        DimCompareOp.LESS_THAN: "select_lt",
        DimCompareOp.LESS_OR_EQUAL: "select_le",
        DimCompareOp.GREATER_THAN: "select_gt",
        DimCompareOp.GREATER_OR_EQUAL: "select_ge",
    }[comparison]
    return dim_expr(op, value, expected, true_value, false_value)


def dim_positive(value: DimensionLike, extent: DimensionLike) -> Dimension:
    """Normalize a possibly-negative index against an extent."""

    return dim_expr("positive", value, extent)


def align_up(value: DimensionLike, alignment: int) -> Dimension:
    if isinstance(alignment, bool) or alignment <= 0:
        raise IRSchemaError("Dimension alignment must be a positive integer.")
    return ceil_div(value, alignment) * alignment


def _to_sympy(value: Dimension):
    try:
        import sympy
    except ImportError as error:
        raise ImportError("DimExpr simplification requires the FlagMega optional dependency 'sympy'.") from error
    variables: dict[str, DimVar] = {}

    def convert(current: Dimension):
        if isinstance(current, DimConst):
            return sympy.Integer(current.fixed)
        if isinstance(current, DimVar):
            existing = variables.get(current.symbol)
            if existing is not None and existing != current:
                raise ValueError(f"Dimension variable {current.symbol!r} has inconsistent bounds.")
            variables[current.symbol] = current
            return sympy.Symbol(current.symbol, integer=True)
        if isinstance(current, UnknownDim):
            raise ValueError("Unknown dimensions cannot be converted to SymPy.")
        values = [convert(operand) for operand in current.operands]
        return _to_sympy_operation(current, sympy, values)

    return sympy, convert(value), variables


from flagmega.ir.types.dim_math import (  # noqa: E402
    _bounds,
    _optional_int,
    _simplify_local,
    _simplify_sympy,
    _to_sympy_operation,
    _validate_expression,
    dim_variable_bounds,
    equivalent_dim,
    evaluate_dim,
    iter_dim_vars,
    simplify_dim,
    substitute_dim,
    try_div_exactly,
)

__all__ = [
    "DimConst", "DimCompareOp", "DimExpr", "DimVar",
    "Dimension", "DimensionKind", "UnknownDim", "align_up",
    "ceil_div", "dim", "dim_abs", "dim_add",
    "dim_clamp", "dim_expr", "dim_lower_bound", "dim_max",
    "dim_min", "dim_mod", "dim_mul", "dim_pow",
    "dim_positive", "dim_select", "equivalent_dim", "dim_upper_bound",
    "evaluate_dim", "floor_div", "is_bounded_rows", "simplify_dim",
    "substitute_dim", "try_div_exactly", "unknown_dim",
    "iter_dim_vars", "dim_variable_bounds",
]
