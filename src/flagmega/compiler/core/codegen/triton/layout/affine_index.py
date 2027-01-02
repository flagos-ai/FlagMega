# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton affine index."""

from __future__ import annotations

import ast
import operator
from collections.abc import Mapping
from dataclasses import dataclass

_INTEGER_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


@dataclass(frozen=True)
class _IndexDomain:
    bounds: Mapping[str, int]
    truncating: bool


def _integer(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _scaled(node: ast.expr, coefficient: int) -> ast.expr:
    if coefficient == 0:
        return ast.Constant(0)
    if (value := _integer(node)) is not None:
        return ast.Constant(value * coefficient)
    if coefficient == 1:
        return node
    return ast.BinOp(node, ast.Mult(), ast.Constant(coefficient))


def _affine_terms(node: ast.expr, coefficient: int = 1):
    """Yield integer multiples of atoms without going inside opaque nodes."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        yield from _affine_terms(node.operand, -coefficient)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        yield from _affine_terms(node.left, coefficient)
        yield from _affine_terms(node.right, -coefficient if isinstance(node.op, ast.Sub) else coefficient)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, right = _integer(node.left), _integer(node.right)
        if left is not None:
            yield from _affine_terms(node.right, coefficient * left)
        elif right is not None:
            yield from _affine_terms(node.left, coefficient * right)
        else:
            yield node, coefficient
    elif (value := _integer(node)) is not None:
        yield ast.Constant(1), coefficient * value
    else:
        yield node, coefficient


def _sum_terms(terms) -> ast.expr:
    result = None
    for node, coefficient in terms:
        if coefficient == 0:
            continue
        if result is None:
            result = _scaled(node, coefficient)
        else:
            result = ast.BinOp(result, ast.Sub() if coefficient < 0 else ast.Add(),
                               _scaled(node, abs(coefficient)))
    return ast.Constant(0) if result is None else result


def _recompose(terms, domain: _IndexDomain) -> ast.expr:
    # A mixed-radix digit and its lower remainder become a single term.
    # Rescan after a match so consecutive digits can recompose in turn.
    terms = list(terms)
    while True:
        remainders = {(ast.dump(node.left), _integer(node.right), coefficient): i
                      for i, (node, coefficient) in enumerate(terms)
                      if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and coefficient}
        for i, (quotient, coefficient) in enumerate(terms):
            if not coefficient or not isinstance(quotient, ast.BinOp):
                continue
            radix = None
            if isinstance(quotient.op, ast.Mod):
                radix, quotient = _integer(quotient.right), quotient.left
                if radix is None or radix <= 0 or not isinstance(quotient, ast.BinOp):
                    continue
            divisor = _integer(quotient.right)
            if not isinstance(quotient.op, ast.FloorDiv) or divisor is None or divisor <= 0:
                continue
            scale, remainder = divmod(coefficient, divisor)
            j = remainders.get((ast.dump(quotient.left), divisor, scale))
            if remainder or j is None or i == j:
                continue
            value = quotient.left
            if radix is not None:
                value = _simplify_division(value, ast.Mod(), radix * divisor, domain)
            terms[i] = value, scale
            terms[j] = terms[j][0], 0
            break
        else:
            return _sum_terms(terms)


def _interval(node: ast.expr, domain: _IndexDomain) -> tuple[int, int] | None:
    if (value := _integer(node)) is not None:
        return value, value
    if isinstance(node, ast.Name) and domain.bounds.get(node.id, 0) > 0:
        return 0, domain.bounds[node.id] - 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        interval = _interval(node.operand, domain)
        return None if interval is None else (-interval[1], -interval[0])
    if not isinstance(node, ast.BinOp):
        return None
    divisor = _integer(node.right)
    lhs = _interval(node.left, domain)
    if isinstance(node.op, ast.Mod) and divisor is not None and divisor > 0:
        if domain.truncating and (lhs is None or lhs[0] < 0):
            return 1 - divisor, divisor - 1
        if lhs is not None and lhs[0] // divisor == lhs[1] // divisor:
            return lhs[0] % divisor, lhs[1] % divisor
        return 0, divisor - 1
    if isinstance(node.op, ast.FloorDiv) and divisor is not None and divisor > 0 and lhs is not None:
        if domain.truncating and lhs[0] < 0:
            return None
        return lhs[0] // divisor, lhs[1] // divisor
    rhs = _interval(node.right, domain)
    if lhs is None or rhs is None:
        return None
    if isinstance(node.op, ast.Add):
        return lhs[0] + rhs[0], lhs[1] + rhs[1]
    if isinstance(node.op, ast.Sub):
        return lhs[0] - rhs[1], lhs[1] - rhs[0]
    if isinstance(node.op, ast.Mult) and (_integer(node.left) is not None or divisor is not None):
        ends = lhs[0] * rhs[0], lhs[1] * rhs[1]
        return min(ends), max(ends)
    return None


def _simplify_division(node: ast.expr, op: ast.operator, divisor: int, domain: _IndexDomain) -> ast.expr:
    division = isinstance(op, ast.FloorDiv)
    if divisor == 1:
        return node if division else ast.Constant(0)
    if isinstance(node, ast.BinOp) and (inner := _integer(node.right)) is not None and inner > 0:
        if division and isinstance(node.op, ast.FloorDiv):
            return _simplify_division(node.left, op, inner * divisor, domain)
        if isinstance(node.op, ast.Mod):
            if divisor >= inner:
                return ast.Constant(0) if division else node
            if inner % divisor == 0:
                if division:
                    quotient = _simplify_division(node.left, op, divisor, domain)
                    return _simplify_division(quotient, ast.Mod(), inner // divisor, domain)
                return _simplify_division(node.left, op, divisor, domain)

    terms = list(_affine_terms(node))
    quotient_terms, remainder_terms = [], []
    for atom, coefficient in terms:
        if coefficient % divisor == 0:
            quotient_terms.append((atom, coefficient // divisor))
        else:
            remainder_terms.append((atom, coefficient))
    interval = _interval(node, domain)
    remainder_node = _sum_terms(remainder_terms)
    # Triton signed tensor operators truncate toward zero. Translating a
    # quotient or remainder across zero is valid only for Euclidean division.
    remainder_range = _interval(remainder_node, domain) if domain.truncating and quotient_terms else None
    if quotient_terms and (not domain.truncating or not remainder_terms or (
        interval is not None and interval[0] >= 0 and remainder_range is not None and remainder_range[0] >= 0
    )):
        remainder = (_simplify_division(remainder_node, op, divisor, domain)
                     if remainder_terms else ast.Constant(0))
        return _sum_terms((*quotient_terms, *_affine_terms(remainder))) if division else remainder

    if (interval is not None and (not domain.truncating or interval[0] >= 0)
            and interval[0] // divisor == interval[1] // divisor):
        quotient = interval[0] // divisor
        if division:
            return ast.Constant(quotient)
        return _sum_terms((*terms, (ast.Constant(1), -quotient * divisor)))
    return ast.BinOp(node, op, ast.Constant(divisor))


def _simplify_index(node: ast.expr, domain: _IndexDomain) -> ast.expr:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _sum_terms(_affine_terms(_simplify_index(node.operand, domain), -1))
    if not isinstance(node, ast.BinOp) or type(node.op) not in _INTEGER_OPERATORS:
        return node
    lhs, rhs = _simplify_index(node.left, domain), _simplify_index(node.right, domain)
    left, right = _integer(lhs), _integer(rhs)
    division = isinstance(node.op, (ast.FloorDiv, ast.Mod))
    if left is not None and right is not None and (right != 0 or not division):
        if (domain.truncating and division and (left < 0 or right < 0)
                and any(isinstance(child, (ast.Name, ast.Call, ast.Subscript, ast.Attribute))
                        for child in ast.walk(node))):
            # A canceled tensor expression cannot switch to constexpr Python
            # division if the quotient or remainder can change sign.
            return node
        return ast.Constant(_INTEGER_OPERATORS[type(node.op)](left, right))
    if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right is not None and right > 0:
        return _simplify_division(lhs, node.op, right, domain)
    expr = ast.BinOp(lhs, node.op, rhs)
    if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        return _recompose(_affine_terms(expr), domain)
    return expr


def simplify_affine_index(
    expression: str, *, bounded_vars: Mapping[str, int] | None = None, _truncating: bool = False,
) -> str:
    """Simplify an integer index on the domain 0 <= variable < bound."""
    node = ast.parse(expression.strip(), mode="eval").body
    return ast.unparse(_simplify_index(node, _IndexDomain(bounded_vars or {}, _truncating)))


def _is_var_divmod(node: ast.expr, index_var: str, op_type: type[ast.operator], tile: int) -> int | None:
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, op_type)
        and isinstance(node.left, ast.Name)
        and node.left.id == index_var
    ):
        divisor = _integer(node.right)
        if divisor is not None and divisor > 0 and divisor % tile == 0:
            return divisor
    return None


def simplify_tiled_affine_offset(expression: str, index_var: str, base_var: str, tile: int) -> str:
    """Hoist tile-invariant ``// d`` and ``% d`` off ``index_var = base_var + lane`` when ``tile | d``."""
    if tile <= 0 or index_var not in expression:
        return expression
    changed = False

    def rewrite(node: ast.expr) -> ast.expr:
        nonlocal changed
        if (divisor := _is_var_divmod(node, index_var, ast.FloorDiv, tile)) is not None:
            changed = True
            return ast.BinOp(ast.Name(base_var, ast.Load()), ast.FloorDiv(), ast.Constant(divisor))
        if (divisor := _is_var_divmod(node, index_var, ast.Mod, tile)) is not None:
            changed = True
            q = ast.BinOp(ast.Name(base_var, ast.Load()), ast.FloorDiv(), ast.Constant(divisor))
            return ast.BinOp(
                ast.Name(index_var, ast.Load()),
                ast.Sub(),
                ast.BinOp(q, ast.Mult(), ast.Constant(divisor)),
            )
        if isinstance(node, ast.BinOp):
            return ast.BinOp(rewrite(node.left), node.op, rewrite(node.right))
        if isinstance(node, ast.UnaryOp):
            return ast.UnaryOp(node.op, rewrite(node.operand))
        return node

    rewritten = rewrite(ast.parse(expression.strip(), mode="eval").body)
    if not changed:
        return expression
    grouped: dict[str, tuple[ast.expr, int]] = {}
    for atom, coeff in _affine_terms(rewritten):
        key = ast.dump(atom)
        prev_atom, prev_coeff = grouped.get(key, (atom, 0))
        grouped[key] = (prev_atom, prev_coeff + coeff)
    return ast.unparse(_sum_terms(grouped.values()))


def simplify_active_predicate(
    predicate: str, *, bounded_vars: Mapping[str, int] | None = None, _truncating: bool = False,
) -> str:
    """Drop proven comparisons from a conjunction of Triton masks."""
    domain = _IndexDomain(bounded_vars or {}, _truncating)

    def simplify(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            left, right = simplify(node.left), simplify(node.right)
            if isinstance(left, ast.Constant) and left.value is True:
                return right
            if isinstance(right, ast.Constant) and right.value is True:
                return left
            return ast.BinOp(left, node.op, right)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
            left = _simplify_index(node.left, domain)
            right = _simplify_index(node.comparators[0], domain)
            lhs, rhs = _interval(left, domain), _interval(right, domain)
            if lhs is not None and rhs is not None and lhs[1] < rhs[0]:
                return ast.Constant(True)
            return ast.Compare(left, node.ops, [right])
        return node

    return ast.unparse(simplify(ast.parse(predicate.strip(), mode="eval").body))
