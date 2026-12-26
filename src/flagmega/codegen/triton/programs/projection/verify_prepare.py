# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton verify prepare."""

from collections import defaultdict
from dataclasses import replace

from flagmega.codegen.triton.programs.projection.verify_binding import (
    _configure,
    _is_q6_verify,
    _parameters,
    _rows,
    _semantic,
)
from flagmega.codegen.triton.programs.q8_epilogue import _call_field
from flagmega.dialects.quantized.q6_k_q8_1.ops.prepare import Q6KQ8_1Prepare
from flagmega.ir import TensorType, TupleType
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.data_type import DType
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.rules.neutral.helpers.utility import make_node


def _q8_producer(source, nodes):
    producer = source
    if source.op == "builtin.get_item" and source.attrs["index"] == 0:
        producer = nodes[source.inputs[0]]
    params = _parameters(producer)
    if (_is_q6_verify(producer) and producer.attrs["semantic_attrs"].get("paired_swiglu")
            and producer is source):
        return producer
    if source.op == "tir.buffer_view" and source.attrs.get("alias_kind") == "reshape":
        attention = nodes[source.inputs[0]]
        value = getattr(attention.type, "tensor", attention.type)
        if (_semantic(attention) == "nn.dsa_paged_attention_gated"
                and _parameters(attention).get("variant") == "sm120_paged_flash"
                and isinstance(value, TensorType) and value.rank == 3
                and is_bounded_rows(value.shape[0], max_rows=MAX_SMALL_T) and value.shape[-1].is_fixed):
            return attention
    if params.get("hc8_verify_m8") or (
        params.get("hc8_pre_mix_rows") and producer is not source
    ) or (params.get("variant") == "sm120_token_scan" and params.get("transactional_verify")
          and producer is not source):
        return producer


def _pack_producer(producer, source, nodes, users, replacements):
    packed_id = producer.id + ".verify_q8"
    fused_id = producer.id + ".verify_epilogue"
    if packed_id in nodes or fused_id in nodes:
        return None
    (selected,) = replacements.get(producer.id, (producer,))
    packed_type = Q6KQ8_1Prepare.infer_type((source,), {"k": _rows(source.type).shape[1].fixed_value})
    fields = producer.type.fields if isinstance(producer.type, TupleType) else (producer.type,)
    if isinstance(producer.type, TupleType):
        if any(user is None or user.op != "builtin.get_item" for user in users[producer.id]):
            return None
        fused_id = producer.id
    retain = (_semantic(producer) != "nn.gdn_recurrent_core"
              or any(user.id != source.id and user.attrs["index"] == 0 for user in users[producer.id])
              or any(user is None or not _is_q6_verify(user) or user.inputs[0] != source.id
                     for user in users[source.id]))
    index = len(fields)
    if not retain:
        # Keep the state field at its existing index and replace the dead float field.
        index = 0
        fields = (packed_type, *fields[1:])
        replacements[source.id] = ()
        result_type = TupleType(fields)
    else:
        result_type = TupleType((*fields, packed_type))
    schedule = {"verify_q8_token_quads": True} if _is_q6_verify(producer) else {}
    fused = _configure(replace(selected, id=fused_id, type=result_type), verify_q8_output=index, **schedule)
    prefix = (fused,)
    if fused_id != producer.id:
        prefix += (make_node("builtin.get_item", producer.id, (fused,), {"index": 0}, producer.metadata),)
    packed = make_node("builtin.get_item", packed_id, (fused,), {"index": index}, {})
    replacements[producer.id] = (*prefix, packed)
    return packed


class _PrepareFusion:
    def __init__(self, nodes, users, functions, entry):
        self.nodes = nodes
        self.users = users
        self.nested = {fn.name: fn for fn in functions if fn.name != entry and "region_kind" not in fn.attrs}
        self.callers = defaultdict(list)
        for node in nodes.values():
            if node.op == "tir.call" and node.attrs["callee"] in self.nested:
                self.callers[node.attrs["callee"]].append(node)
        self.replacements = {}
        self.packed_by_producer = {}
        self.packed_at_call = {}
        self.exports = defaultdict(dict)
        self.imports = defaultdict(dict)

    def pack_source(self, source):
        crossing = _call_field(source, self.nodes, self.nested)
        inner = source
        if crossing is not None:
            call, callee, field = crossing
            inner = self.nodes[callee.outputs[field]]
            if (inner.type != source.type or source.id + ".verify_q8" in self.nodes or any(
                not isinstance(caller.type, TupleType)
                or any(user is None or user.op != "builtin.get_item" for user in self.users[caller.id])
                for caller in self.callers[callee.name]
            )):
                return None
        producer = _q8_producer(inner, self.nodes)
        if producer is None:
            return None
        if producer.id not in self.packed_by_producer:
            if _is_q6_verify(producer) and any(
                user is None or not _is_q6_verify(user) or user.inputs[0] != producer.id
                for user in self.users[producer.id]
            ):
                return None
            packed = _pack_producer(producer, inner, self.nodes, self.users, self.replacements)
            if packed is None:
                return None
            self.packed_by_producer[producer.id] = packed
        packed = self.packed_by_producer[producer.id]
        if crossing is None:
            return packed
        fields = self.exports[callee.name]
        if packed.id not in fields:
            fields[packed.id] = packed, len(callee.outputs) + len(fields)
        if source.id not in self.packed_at_call:
            call_type = TupleType((*call.type.fields, *(item.type for item, _ in fields.values())))
            self.packed_at_call[source.id] = make_node(
                "builtin.get_item", source.id + ".verify_q8", (replace(call, type=call_type),),
                {"index": fields[packed.id][1]}, {},
            )
            self.replacements[source.id] = (source, self.packed_at_call[source.id])
        return self.packed_at_call[source.id]

    def pack_formal(self, source, fn):
        if source.id in self.imports[fn.name]:
            return self.imports[fn.name][source.id][0]
        actuals = self.callers[fn.name]
        if not actuals:
            return None
        slot = fn.parameters.index(source.id)
        packed = [self.pack_source(self.nodes[call.inputs[slot]]) for call in actuals]
        if any(value is None for value in packed) or any(value.type != packed[0].type for value in packed[1:]):
            return None
        name = source.id + ".verify_q8"
        if name in self.nodes:
            return None
        formal = replace(source, id=name, type=packed[0].type, attrs={**source.attrs, "name": name})
        self.replacements[source.id] = (source, formal)
        self.imports[fn.name][source.id] = formal, dict(zip((call.id for call in actuals), packed, strict=True))
        return formal

    def rewrite_functions(self, functions):
        for name, fields in self.exports.items():
            packed = tuple(item for item, _ in fields.values())
            callee = self.nested[name]
            self.nested[name] = replace(callee, outputs=(*callee.outputs, *(item.id for item in packed)))
            for call in self.callers[name]:
                result_type = TupleType((*call.type.fields, *(value.type for value in packed)))
                self.replacements[call.id] = (replace(call, type=result_type),)
        for name, fields in self.imports.items():
            if not fields:
                continue
            callee = self.nested[name]
            self.nested[name] = replace(callee, parameters=(*callee.parameters, *(v.id for v, _ in fields.values())))
            for call in self.callers[name]:
                (rewritten,) = self.replacements.get(call.id, (call,))
                inputs = (*rewritten.inputs, *(actuals[call.id].id for _, actuals in fields.values()))
                self.replacements[call.id] = (replace(rewritten, inputs=inputs),)
        return tuple(self.nested.get(fn.name, fn) for fn in functions)


def _fuse_prepares(nodes, users, functions, entry):
    fusion = _PrepareFusion(nodes, users, functions, entry)
    formal_owners = {value: fn for fn in fusion.nested.values() for value in fn.parameters}
    for node in nodes.values():
        params = _parameters(node)
        if not _is_q6_verify(node):
            continue
        source = nodes[node.inputs[0]]
        value = _rows(source.type)
        if value is None or value.dtype != DType.FLOAT32 or value.shape[1].fixed_value % 512:
            continue
        owner = formal_owners.get(source.id)
        packed = fusion.pack_source(source) if owner is None else fusion.pack_formal(source, owner)
        if packed is None:
            continue
        distribution = params.get("distribution")
        updates = {"verify_q8_input_k": value.shape[1].fixed_value}
        if distribution is not None:
            updates["distribution"] = {**distribution, "input_types": (packed.type, *distribution["input_types"][1:])}
        if "workspaces" in params:
            updates["workspaces"] = tuple(
                workspace for workspace in params["workspaces"]
                if workspace["name"] not in {"q8_words", "q8_scales", "q8_bias"}
            )
        fusion.replacements[node.id] = (_configure(replace(node, inputs=(packed.id, *node.inputs[1:])), **updates),)
    return fusion.replacements, fusion.rewrite_functions(functions)
