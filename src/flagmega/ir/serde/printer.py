# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact nncase-style diagnostic printers for FlagMega IR and TIR."""

from __future__ import annotations

from collections.abc import Callable

from flagmega.ir.core.model import (
    IRModule,
    Node,
)
from flagmega.ir.ops.core import get_definition
from flagmega.ir.serde.print_symbols import GraphPrintSymbols, function_node_scopes
from flagmega.ir.serde.print_weights import WeightPrintAnalysis
from flagmega.ir.types import DType

_DTYPE_DISPLAY_NAMES = {
    DType.BOOL: "bool",
    DType.INT32: "i32",
    DType.INT64: "i64",
    DType.BFLOAT16: "bf16",
    DType.FLOAT16: "f16",
    DType.FLOAT32: "f32",
    DType.FLOAT8_E4M3FN: "F8_E4M3",
    DType.UINT8: "U8",
}


from flagmega.ir.serde.format_tir import _append_buffer_plan, _append_execution_functions, _append_prim_functions
from flagmega.ir.serde.format_types import _attributes, _effect_text, _script_type_text, _type_text, _value_text


def text_source(module: IRModule, *, weight_analysis: WeightPrintAnalysis | None = None) -> str:
    """Return the compact derived view appropriate for the module dialect."""

    render = script_source if module.dialect in {"semantic_tir", "bufferized_tir"} else il_source
    return render(module, weight_analysis=weight_analysis)


def companion_suffix(module: IRModule) -> str:
    return ".script" if module.dialect in {"semantic_tir", "bufferized_tir"} else ".il"


def il_source(module: IRModule, *, weight_analysis: WeightPrintAnalysis | None = None) -> str:
    lines = [
        f"// FlagMega {module.dialect} stage={module.stage} semantic_hash={module.semantic_hash}",
    ]
    weight_analysis = weight_analysis or WeightPrintAnalysis.analyze(module)
    _append_prim_functions(lines, module)
    _append_execution_functions(lines, module)
    scopes = function_node_scopes(module)
    for function in module.functions:
        symbols = GraphPrintSymbols(scopes[function.name], _il_node, weight_analysis.values)
        parameters = ", ".join(
            f"%{node_id}: {_type_text(module.node_map[node_id].type)}"
            for node_id in function.parameters
        )
        parameter_types = ", ".join(
            _type_text(module.node_map[node_id].type)
            for node_id in function.parameters
        )
        outputs = ", ".join(_type_text(module.node_map[node_id].type) for node_id in function.outputs)
        lines.append(f"%{function.name} = fn({parameters}): // ({parameter_types}) -> ({outputs})")
        lines.append("{")
        _append_weights_section(lines, symbols, weight_analysis.recipes[function.name], tir=False)
        for node in symbols.body:
            lines.append(f"  {symbols.lhs(node)} = {_il_node(node, symbols.reference)}: // "
                         f"{_type_text(node.type)}{_effect_text(node)} name={node.id!r}")
        returned = ", ".join(symbols.reference(node_id) for node_id in function.outputs)
        lines.append(f"  return ({returned})")
        lines.append("}")
    if module.selection_points:
        lines.append("")
        lines.append("// selections")
        selected = module.selection_map
        for point in module.selection_points:
            record = selected.get(point.id)
            candidate = point.default_candidate if record is None else record.candidate_id
            origin = "unapplied" if record is None else record.origin
            lines.append(f"select {point.id} = {candidate} // kind={point.kind}, origin={origin}")
    lines.append("")
    return "\n".join(lines)


def script_source(module: IRModule, *, weight_analysis: WeightPrintAnalysis | None = None) -> str:
    lines = [
        f"// FlagMega {module.dialect} stage={module.stage} semantic_hash={module.semantic_hash}",
    ]
    weight_analysis = weight_analysis or WeightPrintAnalysis.analyze(module)
    _append_prim_functions(lines, module)
    _append_execution_functions(lines, module)
    scopes = function_node_scopes(module)
    for function in module.functions:
        symbols = GraphPrintSymbols(scopes[function.name], _script_node, weight_analysis.values)
        parameters = ", ".join(
            f"%{node_id}: {_script_type_text(module.node_map[node_id].type)}"
            for node_id in function.parameters
        )
        lines.append(f'T.PrimFunc("{function.name}", {parameters}).Body(')
        _append_weights_section(lines, symbols, weight_analysis.recipes[function.name], tir=True)
        for node in symbols.body:
            lines.append(
                f"  {symbols.lhs(node)} = {_script_node(node, symbols.reference)} // "
                f"{_script_type_text(node.type)}{_effect_text(node)} name={node.id!r}")
        returned = ", ".join(symbols.reference(node_id) for node_id in function.outputs)
        lines.append(f"  T.Return({returned})")
        lines.append(")")
    _append_buffer_plan(lines, module)
    if module.selection_points:
        lines.append("")
        lines.append("// selections")
        for record in module.selections:
            lines.append(
                f"T.Select({record.point_id!r}, {record.candidate_id!r}, "
                f"origin={record.origin!r}, policy={record.policy!r})")
    lines.append("")
    return "\n".join(lines)


def _leaf_text(node: Node, *, script: bool = False) -> str | None:
    if node.op not in {"builtin.weight", "builtin.const_asset", "builtin.scalar_const",
                       "builtin.splat_const", "tir.scalar_const"}:
        return None
    prefix = "T." if script else ""
    type_text = _script_type_text(node.type) if script else _type_text(node.type)
    if node.op == "builtin.weight":
        fields = [type_text, repr(node.attrs["name"]), f"Source: {node.attrs['source']!r}"]
        if node.attrs["key"] != node.attrs["name"]:
            fields.append(f"Key: {node.attrs['key']!r}")
        if node.attrs.get("source_hash") is not None:
            fields.append(f"SourceHash: {node.attrs['source_hash']!r}")
        return f"{prefix}WeightRef({', '.join(fields)})"
    if node.op == "builtin.const_asset":
        return (f"{prefix}ConstAssetRef({type_text}, Recipe: {node.attrs['recipe']!r}, "
                f"Output: {node.attrs['output']!r})")
    if node.op in {"builtin.scalar_const", "builtin.splat_const", "tir.scalar_const"}:
        value = repr(node.attrs["value"])
        if node.op == "builtin.splat_const":
            value = f"splat({value})"
        return f"{'T.Const' if script else 'const'}({type_text} : {value})"
    return None


def _il_node(node: Node, reference: Callable[[str], str] | None = None) -> str:
    leaf = _leaf_text(node)
    if leaf is not None:
        return leaf
    inputs = ", ".join(reference(value) if reference else f"%{value}" for value in node.inputs)
    if node.op == "builtin.get_item":
        return f"GetItem({inputs}, {node.attrs['index']})"
    op_name = get_definition(node.op).display_name
    attributes = _attributes(node.attrs)
    arguments = ", ".join(value for value in (attributes, inputs) if value)
    return f"{op_name}({arguments})"


def _script_node(node: Node, reference: Callable[[str], str] | None = None) -> str:
    leaf = _leaf_text(node, script=True)
    if leaf is not None:
        return leaf
    inputs = ", ".join(reference(value) if reference else f"%{value}" for value in node.inputs)
    if node.op == "tir.buffer":
        return (
            f"T.Buffer({_script_type_text(node.type)}, Name: {node.id!r}, storage={node.attrs.get('storage')!r}, "
            f"alignment={node.attrs.get('alignment')}, key={node.attrs.get('key')!r})")
    if node.op == "tir.kernel":
        attributes = (
            f"SemanticOp: {node.attrs.get('semantic_op')!r}, "
            f"Candidate: {node.attrs.get('candidate')!r}, "
            f"Parameters: {_value_text(node.attrs.get('parameters', {}), script=True)}"
        )
        arguments = ", ".join(value for value in (attributes, inputs) if value)
        return f"T.Kernel({arguments})"
    if node.op == "builtin.call":
        return f"Call(@{node.attrs['callee']}, {inputs})"
    if node.op == "tir.call":
        return f"T.Call(@{node.attrs['callee']}, {inputs})"
    if node.op == "builtin.get_item":
        return f"T.GetItem({inputs}, {node.attrs['index']})"
    if node.op == "tir.barrier":
        return f"T.Barrier({_attributes(node.attrs, script=True)})"
    arguments = ", ".join(value for value in (_attributes(node.attrs, script=True), inputs) if value)
    return f"{get_definition(node.op).display_name}({arguments})"


def _append_weights_section(lines: list[str], symbols: GraphPrintSymbols, recipes, *, tir: bool) -> None:
    if not symbols.weights and not recipes:
        return
    lines.extend(("  weights {", "    // display grouping only; not an execution schedule"))
    _append_constant_recipes(lines, recipes, tir=tir, indent="    ")
    render = _script_node if tir else _il_node
    type_text = _script_type_text if tir else _type_text
    separator = " // " if tir else ": // "
    for node in symbols.weights:
        lines.append(f"    {symbols.lhs(node)} = {render(node, symbols.reference)}{separator}"
                     f"{type_text(node.type)}{_effect_text(node)} name={node.id!r}")
    lines.extend(("  }", "  // compute"))


def _append_constant_recipes(lines: list[str], recipes, *, tir: bool, indent: str = "") -> None:
    for recipe in recipes:
        render = _script_node if tir else _il_node
        symbols = GraphPrintSymbols(recipe.nodes, render)
        prefix = "T.ConstantRecipe" if tir else "constant_recipe"
        lines.append(f"{indent}{prefix} {recipe.id} // fingerprint={recipe.fingerprint}")
        lines.append(f"{indent}{{")
        for node in symbols.nodes:
            rendered = render(node, symbols.reference)
            type_text = _script_type_text(node.type) if tir else _type_text(node.type)
            lines.append(
                f"{indent}  {symbols.lhs(node)} = {rendered}: // "
                f"{type_text}{_effect_text(node)} name={node.id!r}"
            )
        lines.append(f"{indent}  yield (" + ", ".join(symbols.reference(value) for value in recipe.outputs) + ")")
        lines.append(f"{indent}}}")
