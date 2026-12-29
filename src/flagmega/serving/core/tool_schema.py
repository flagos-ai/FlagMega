# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Strict RFC 8259 JSON decoding, JSON Schema coercion, and tool-call body parsing."""

from __future__ import annotations

import decimal
import json
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_XML_FUNCTION_RE = re.compile(r"<function=([^<>/\s]+)>\s*(.*)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^<>\s]+)>(.*?)</parameter>", re.DOTALL)


@dataclass(frozen=True)
class ParsedToolCall:
    """One structured tool invocation extracted from model output."""

    id: str
    name: str
    arguments: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False, allow_nan=False),
            },
        }

    def to_ollama(self) -> dict[str, Any]:
        return {
            "function": {
                "name": self.name,
                "arguments": dict(self.arguments),
            }
        }

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": dict(self.arguments),
        }


@dataclass(frozen=True)
class ParsedAssistantOutput:
    """Structured assistant turn split into thinking, visible content, and tool calls."""

    content: str
    thinking: str = ""
    tool_calls: tuple[ParsedToolCall, ...] = ()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {token}")
    return value


def strict_json_loads(raw: str) -> Any:
    """Decode strict RFC 8259 JSON, rejecting NaN/Infinity and overflowing floats."""
    return json.loads(
        raw,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )


def normalize_tools(raw_tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize Anthropic, OpenAI, or bare tool definitions into standard function schemas."""
    if not raw_tools:
        return []
    result: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, Mapping):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), Mapping):
            fn = dict(item["function"])
            result.append({"type": "function", "function": fn})
            continue
        if "function" in item and isinstance(item["function"], Mapping):
            result.append({"type": "function", "function": dict(item["function"])})
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        params = item.get("input_schema") or item.get("parameters") or {"type": "object", "properties": {}}
        fn_def: dict[str, Any] = {
            "name": name,
            "description": str(item.get("description") or ""),
            "parameters": dict(params) if isinstance(params, Mapping) else {"type": "object", "properties": {}},
        }
        result.append({"type": "function", "function": fn_def})
    return result


def _resolve_local_schema_ref(ref: str, root: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not isinstance(root, Mapping) or not ref.startswith("#/"):
        return None
    node: Any = root
    for segment in ref[2:].split("/"):
        key = segment.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, Mapping) else None


def _json_value_schema_type(value: Any) -> str | None:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return None


def _infer_types_from_values(schema: Mapping[str, Any]) -> set[str]:
    types: set[str] = set()
    if "const" in schema:
        inferred = _json_value_schema_type(schema["const"])
        if inferred is not None:
            types.add(inferred)
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes, bytearray)):
        for item in enum_vals:
            inferred = _json_value_schema_type(item)
            if inferred is not None:
                types.add(inferred)
    return types


def _expand_numeric_subtype(types: frozenset[str]) -> frozenset[str]:
    return types | {"integer"} if "number" in types else types


def _intersect_schema_types(
    lhs: frozenset[str] | None,
    rhs: frozenset[str] | None,
) -> frozenset[str] | None:
    if lhs is None:
        return rhs
    if rhs is None:
        return lhs
    return _expand_numeric_subtype(lhs) & _expand_numeric_subtype(rhs)


def _schema_allowed_types(
    schema: Mapping[str, Any] | None,
    *,
    root: Mapping[str, Any] | None = None,
    _seen: frozenset[str] = frozenset(),
) -> frozenset[str] | None:
    """Infer the allowed JSON Schema primitive types, or ``None`` if unconstrained."""
    if not isinstance(schema, Mapping):
        return None
    allowed: frozenset[str] | None = None
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in _seen:
        target = _resolve_local_schema_ref(ref, root)
        if target is not None:
            allowed = _intersect_schema_types(
                allowed,
                _schema_allowed_types(target, root=root, _seen=_seen | {ref}),
            )
    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        allowed = _intersect_schema_types(allowed, frozenset({raw_type}))
    elif isinstance(raw_type, Sequence) and not isinstance(raw_type, (str, bytes, bytearray)):
        allowed = _intersect_schema_types(
            allowed, frozenset(entry for entry in raw_type if isinstance(entry, str)),
        )
    value_types = _infer_types_from_values(schema)
    if value_types:
        allowed = _intersect_schema_types(allowed, frozenset(value_types))
    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, Sequence) and not isinstance(variants, (str, bytes, bytearray)):
            branch_union = _union_variant_types(variants, root=root, _seen=_seen)
            allowed = _intersect_schema_types(allowed, branch_union)
    all_of = schema.get("allOf")
    if isinstance(all_of, Sequence) and not isinstance(all_of, (str, bytes, bytearray)):
        for variant in all_of:
            if isinstance(variant, Mapping):
                allowed = _intersect_schema_types(
                    allowed, _schema_allowed_types(variant, root=root, _seen=_seen),
                )
    if schema.get("nullable") is True and allowed:
        allowed = allowed | {"null"}
    return allowed


def _union_variant_types(
    variants: Sequence[Any],
    *,
    root: Mapping[str, Any] | None,
    _seen: frozenset[str],
) -> frozenset[str] | None:
    combined: set[str] = set()
    saw_mapping = False
    for variant in variants:
        if not isinstance(variant, Mapping):
            continue
        saw_mapping = True
        branch = _schema_allowed_types(variant, root=root, _seen=_seen)
        if branch is None:
            return None
        combined.update(branch)
    return frozenset(combined) if saw_mapping else None


def _matches_schema_type(value: Any, declared: frozenset[str]) -> bool:
    if value is None:
        return "null" in declared
    if isinstance(value, bool):
        return "boolean" in declared
    if isinstance(value, int):
        return "integer" in declared or "number" in declared
    if isinstance(value, float):
        return "number" in declared or ("integer" in declared and value.is_integer())
    if isinstance(value, list):
        return "array" in declared
    if isinstance(value, dict):
        return "object" in declared
    if isinstance(value, str):
        return "string" in declared
    return False


def _parse_exact_integral_json_number(candidate: str) -> int | None:
    """Parse an exact integer from a finite JSON decimal/scientific string without float64 loss."""
    try:
        dec = decimal.Decimal(candidate)
    except decimal.InvalidOperation:
        return None
    if dec.is_zero():
        return 0
    sign, digits, exp = dec.as_tuple()
    if not isinstance(exp, int):
        return None
    if exp >= 0:
        if len(digits) + exp > 310:
            return None
        value = int("".join(str(d) for d in digits)) * (10**exp)
        return -value if sign else value
    frac_len = -exp
    if frac_len >= len(digits) or any(d != 0 for d in digits[-frac_len:]):
        return None
    value = int("".join(str(d) for d in digits[:-frac_len]))
    return -value if sign else value


def _coerce_parsed_schema_value(
    parsed: Any,
    declared: frozenset[str],
    raw: str,
    candidate: str,
) -> Any:
    if isinstance(parsed, float) and "integer" in declared and "number" not in declared:
        exact = _parse_exact_integral_json_number(candidate)
        return exact if exact is not None else raw
    if not _matches_schema_type(parsed, declared):
        return raw
    return parsed


def _merge_property_schema(
    target: dict[str, Mapping[str, Any]],
    key: str,
    schema: Mapping[str, Any],
) -> None:
    existing = target.get(key)
    target[key] = schema if existing is None else {"allOf": [existing, schema]}


def _extract_object_properties(
    schema: Mapping[str, Any] | None,
    *,
    root: Mapping[str, Any],
    _seen: frozenset[str] = frozenset(),
) -> dict[str, Mapping[str, Any]]:
    """Extract parameter properties, resolving root ``$ref`` and ``allOf`` compositions."""
    if not isinstance(schema, Mapping):
        return {}
    props: dict[str, Mapping[str, Any]] = {}
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in _seen:
        target = _resolve_local_schema_ref(ref, root)
        if target is not None:
            for key, value in _extract_object_properties(target, root=root, _seen=_seen | {ref}).items():
                _merge_property_schema(props, key, value)
    all_of = schema.get("allOf")
    if isinstance(all_of, Sequence) and not isinstance(all_of, (str, bytes, bytearray)):
        for variant in all_of:
            if isinstance(variant, Mapping):
                for key, value in _extract_object_properties(variant, root=root, _seen=_seen).items():
                    _merge_property_schema(props, key, value)
    direct = schema.get("properties")
    if isinstance(direct, Mapping):
        for key, value in direct.items():
            if isinstance(value, Mapping):
                _merge_property_schema(props, str(key), value)
    return props


def _build_tool_param_schemas(
    tools: Sequence[Mapping[str, Any]] | None,
) -> dict[str, tuple[Mapping[str, Any], dict[str, Mapping[str, Any]]]]:
    schemas: dict[str, tuple[Mapping[str, Any], dict[str, Mapping[str, Any]]]] = {}
    for item in normalize_tools(tools):
        fn = item.get("function")
        if not isinstance(fn, Mapping):
            continue
        name = str(fn.get("name") or "").strip()
        params = fn.get("parameters") or fn.get("input_schema")
        if not name or not isinstance(params, Mapping):
            continue
        props = _extract_object_properties(params, root=params)
        if props:
            schemas[name] = (params, props)
    return schemas


def _coerce_xml_value(
    raw: str,
    schema: Mapping[str, Any] | None = None,
    *,
    schema_root: Mapping[str, Any] | None = None,
) -> Any:
    if not raw:
        return ""
    declared = _schema_allowed_types(schema, root=schema_root)
    if declared is not None:
        if not declared or declared == frozenset({"string"}):
            return raw
        if "string" not in declared:
            candidate = raw.strip()
            if not candidate:
                return raw
            try:
                parsed = strict_json_loads(candidate)
            except ValueError:
                return raw
            return _coerce_parsed_schema_value(parsed, declared, raw, candidate)
        non_string = declared - {"string"}
        if raw == raw.strip() and (raw[0] in "{[0123456789-" or raw in {"true", "false", "null"}):
            try:
                parsed = strict_json_loads(raw)
            except ValueError:
                return raw
            return _coerce_parsed_schema_value(parsed, non_string, raw, raw)
        return raw
    if raw == raw.strip() and (raw[0] in "{[0123456789-" or raw in {"true", "false", "null"}):
        try:
            return strict_json_loads(raw)
        except ValueError:
            return raw
    return raw


def _strip_single_wrapper_newline(raw: str) -> str:
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\r\n"):
        raw = raw[:-2]
    elif raw.endswith("\n"):
        raw = raw[:-1]
    return raw


def _normalize_json_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = strict_json_loads(raw_args)
        except ValueError:
            return {"raw": raw_args}
        if isinstance(parsed, Mapping):
            return dict(parsed)
        return {"raw": raw_args}
    return {"raw": raw_args}


def _parse_xml_parameters(
    inner: str,
    tool_props: Mapping[str, Mapping[str, Any]],
    schema_root: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Parse XML parameters strictly, rejecting any non-whitespace stray text or tags between them."""
    args: dict[str, Any] = {}
    pos = 0
    for param_match in _XML_PARAM_RE.finditer(inner):
        if inner[pos:param_match.start()].strip():
            return None
        key = param_match.group(1).strip()
        val_raw = _strip_single_wrapper_newline(param_match.group(2))
        args[key] = _coerce_xml_value(val_raw, tool_props.get(key), schema_root=schema_root)
        pos = param_match.end()
    if inner[pos:].strip():
        return None
    return args


def _parse_single_tool_call(
    body: str,
    *,
    id_prefix: str = "toolu_",
    param_schemas: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Mapping[str, Any]]]] | None = None,
) -> ParsedToolCall | None:
    stripped = body.strip()
    if not stripped:
        return None
    fn_match = _XML_FUNCTION_RE.fullmatch(stripped)
    if fn_match is not None:
        name = fn_match.group(1).strip()
        inner = fn_match.group(2)
        schema_entry = param_schemas.get(name) if param_schemas else None
        schema_root, tool_props = schema_entry if schema_entry is not None else (None, {})
        args = _parse_xml_parameters(inner, tool_props, schema_root)
        if name and args is not None:
            return ParsedToolCall(id=f"{id_prefix}{uuid.uuid4().hex[:20]}", name=name, arguments=args)

    try:
        obj = strict_json_loads(stripped)
    except ValueError:
        return None
    if not isinstance(obj, Mapping):
        return None
    name = str(obj.get("name") or "").strip()
    if not name:
        return None
    raw_args = obj.get("arguments", obj.get("input", {}))
    args_dict = _normalize_json_tool_arguments(raw_args)
    return ParsedToolCall(id=f"{id_prefix}{uuid.uuid4().hex[:20]}", name=name, arguments=args_dict)


def _is_relaxed_json_tool_call(body: str) -> bool:
    """Whether ``body`` is a syntactically complete JSON tool call rejected only for non-finite numbers."""
    stripped = body.strip()
    if not stripped.startswith("{"):
        return False
    try:
        obj = json.loads(stripped)
    except ValueError:
        return False
    return isinstance(obj, Mapping) and bool(str(obj.get("name") or "").strip())
