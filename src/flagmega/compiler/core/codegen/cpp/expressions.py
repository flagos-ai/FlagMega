# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Translate typed scalar and register expressions into C++."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence

from flagmega.compiler.core.codegen.cpp.index_expressions import _Translator
from flagmega.errors import CodegenError

# Scalar dtype spellings. Only the types the generated kernels actually load
# are listed; an unlisted dtype must raise rather than guess a C++ name.
_CPP_SCALAR_TYPES: Mapping[str, str] = {
    "bool": "bool",
    "int8": "signed char",
    "uint8": "unsigned char",
    "int16": "short",
    "uint16": "unsigned short",
    "int32": "int",
    "uint32": "unsigned int",
    "int64": "long long",
    "uint64": "unsigned long long",
    "float16": "_Float16",
    "bfloat16": "ftt::bfloat16_t",
    "float32": "float",
    "float64": "double",
}


# Triton scalar intrinsics that have a direct FTT or libm equivalent. The
# values are C++ callables taking the same argument count.
def cpp_scalar_type(dtype: str) -> str:
    """Return the C++ spelling of one serialized FlagMega scalar dtype."""

    try:
        return _CPP_SCALAR_TYPES[str(dtype)]
    except KeyError as error:
        raise CodegenError(
            f"FTT has no C++ scalar spelling for dtype {dtype!r}."
        ) from error


def translate(
    expression: object,
    *,
    scalar_types: Mapping[str, str] | None = None,
    rdata_chunks: Sequence[tuple[int, int]] | None = None,
    used_chunks: set[int] | None = None,
    allow_bare_rdata: bool = False,
) -> str:
    """Translate one renderer expression string into a C++ expression."""

    # The renderers emit multi-line expressions and indented argument lists, so
    # strip surrounding whitespace before parsing; leading indentation is an
    # `IndentationError` in `eval` mode.
    text = str(expression).strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as error:
        raise CodegenError(
            f"Cannot parse renderer expression for C++ codegen: {text!r} ({error})."
        ) from error
    if allow_bare_rdata and isinstance(tree.body, ast.Name) and tree.body.id == "rdata":
        return "rdata"
    return _Translator(
        text,
        scalar_types=scalar_types,
        rdata_chunks=rdata_chunks,
        used_chunks=used_chunks,
    ).visit(tree.body)


def register_cast(expression: str, dtype: str) -> str:
    """Round one already-emitted FP32 register expression to a supported dtype."""
    if dtype == 'tl.bfloat16':
        return f'ftt::to_float(ftt::to_bfloat16(static_cast<float>({expression})))'
    if dtype == 'tl.float32':
        return f'static_cast<float>({expression})'
    if dtype == 'tl.float16':
        return f'ftt::round_float16(static_cast<float>({expression}))'
    raise CodegenError(f'C++ register fusion does not implement dtype {dtype!r}.')


def translate_register(expression: str, variables: set[str] | frozenset[str]) -> str:
    """Emit one closed scalar expression with only initialized register names."""
    if not isinstance(expression, str):
        raise CodegenError('C++ register fusion requires an expression string.')
    try:
        tree = ast.parse(expression.strip(), mode='eval')
    except SyntaxError as error:
        raise CodegenError(f'Invalid C++ register expression {expression!r}.') from error
    return _RegisterTranslator(expression, frozenset(variables)).visit(tree.body)


class _RegisterTranslator(_Translator):
    def __init__(self, source: str, variables: frozenset[str]) -> None:
        super().__init__(source)
        self.variables = variables

    def _visit_name(self, node: ast.Name) -> str:
        if node.id not in self.variables:
            self.reject(node, f'uninitialized register {node.id!r}')
        return node.id

    def _visit_constant(self, node: ast.Constant) -> str:
        import math
        value = node.value
        if type(value) not in (int, float) or not math.isfinite(value):
            self.reject(node, 'a non-finite or non-numeric register literal')
        return f'{float(value)!r}f'

    def _visit_attribute(self, node: ast.Attribute) -> str:
        self.reject(node, 'an attribute outside a numeric cast or intrinsic')

    def _visit_subscript(self, node: ast.Subscript) -> str:
        self.reject(node, 'a register subscript')

    def _visit_unaryop(self, node: ast.UnaryOp) -> str:
        if isinstance(node.op, ast.USub):
            return f'(-{self.visit(node.operand)})'
        if isinstance(node.op, ast.UAdd):
            return self.visit(node.operand)
        self.reject(node, 'a non-numeric register unary operation')

    def _visit_binop(self, node: ast.BinOp) -> str:
        operators = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/'}
        if type(node.op) not in operators:
            self.reject(node, 'a non-floating register binary operation')
        return f'({self.visit(node.left)} {operators[type(node.op)]} {self.visit(node.right)})'

    def _visit_boolop(self, node: ast.BoolOp) -> str:
        self.reject(node, 'a boolean register operation')

    def _visit_compare(self, node: ast.Compare) -> str:
        self.reject(node, 'a register comparison')

    def _visit_ifexp(self, node: ast.IfExp) -> str:
        self.reject(node, 'a register conditional')

    def _visit_call(self, node: ast.Call) -> str:
        if node.keywords:
            self.reject(node, 'register intrinsic keyword arguments')
        function = node.func
        if isinstance(function, ast.Attribute) and function.attr == 'to':
            if len(node.args) != 1:
                self.reject(node, 'a numeric cast with other than one argument')
            dtype = self._dotted_name(node.args[0])
            return register_cast(self.visit(function.value), dtype)
        name = self._dotted_name(function)
        if name == 'tl.full':
            if (len(node.args) != 3 or not isinstance(node.args[0], ast.Tuple)
                    or node.args[0].elts):
                self.reject(node, 'a non-scalar full register')
            return register_cast(self.visit(node.args[1]), self._dotted_name(node.args[2]))
        intrinsics = {'tl.sigmoid': ('ftt::sigmoid', 1), 'libdevice.exp': ('expf', 1)}
        if name in intrinsics:
            target, arity = intrinsics[name]
            if len(node.args) != arity:
                self.reject(node, f'incorrect arity for {name}')
            return f'{target}({", ".join(self.visit(arg) for arg in node.args)})'
        if name == 'tl.div_rn':
            if len(node.args) != 2:
                self.reject(node, 'incorrect arity for tl.div_rn')
            # CUDA C++ division has FP32 round-to-nearest semantics without
            # fast-math; the normal backend toolchain does not enable it.
            return f'({self.visit(node.args[0])} / {self.visit(node.args[1])})'
        self.reject(node, f'unimplemented register intrinsic {name!r}')
