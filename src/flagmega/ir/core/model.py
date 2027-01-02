# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Immutable, serializable FlagMega expression IR.

The in-memory representation deliberately contains only deterministic Python
values.  Canonical ``.py`` checkpoints are emitted by :mod:`.python_ir` and
can reconstruct every object in this module.
"""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Iterable, Mapping
from enum import Enum
from threading import RLock
from typing import Any

from flagmega.ir.core.attributes import (
    _FrozenMapping as _FrozenMapping,
)
from flagmega.ir.core.attributes import (
    _to_data as _to_data,
)
from flagmega.ir.core.attributes import (
    canonical_attributes as canonical_attributes,
)
from flagmega.ir.core.module import (
    IR_VERSION as IR_VERSION,
)
from flagmega.ir.core.module import (
    IRModule as IRModule,
)
from flagmega.ir.core.module import (
    function_module as function_module,
)
from flagmega.ir.core.module import (
    remove_unused_nodes as remove_unused_nodes,
)
from flagmega.ir.core.node import (
    PURE as PURE,
)
from flagmega.ir.core.node import (
    Effect as Effect,
)
from flagmega.ir.core.node import (
    EffectKind as EffectKind,
)
from flagmega.ir.core.node import (
    Function as Function,
)
from flagmega.ir.core.node import (
    Node as Node,
)
from flagmega.ir.core.node import (
    effect as effect,
)
from flagmega.ir.core.selection_records import (
    Candidate as Candidate,
)
from flagmega.ir.core.selection_records import (
    ProvenanceRecord as ProvenanceRecord,
)
from flagmega.ir.core.selection_records import (
    SelectionPoint as SelectionPoint,
)
from flagmega.ir.core.selection_records import (
    SelectionRecord as SelectionRecord,
)
from flagmega.ir.core.value_types import (
    AnyType as AnyType,
)
from flagmega.ir.core.value_types import (
    CallableType as CallableType,
)
from flagmega.ir.core.value_types import (
    DistributedType as DistributedType,
)
from flagmega.ir.core.value_types import (
    InvalidType as InvalidType,
)
from flagmega.ir.core.value_types import (
    NoneType as NoneType,
)
from flagmega.ir.core.value_types import (
    RefType as RefType,
)
from flagmega.ir.core.value_types import (
    TensorLayout as TensorLayout,
)
from flagmega.ir.core.value_types import (
    TensorType as TensorType,
)
from flagmega.ir.core.value_types import (
    TupleType as TupleType,
)
from flagmega.ir.core.value_types import (
    contains_distributed as contains_distributed,
)
from flagmega.ir.core.value_types import (
    logical_type as logical_type,
)
from flagmega.ir.core.value_types import (
    tensor_type as tensor_type,
)
from flagmega.ir.core.value_types import (
    type_device_domain as type_device_domain,
)
from flagmega.ir.core.value_types import (
    type_device_domains as type_device_domains,
)
from flagmega.ir.core.value_types import (
    type_from_data as type_from_data,
)
from flagmega.ir.core.value_types import (
    with_device_domain as with_device_domain,
)
from flagmega.ir.schemas.constant_recipe import ConstantRecipe
from flagmega.ir.types import (
    DType as DType,
)
from flagmega.ir.types import (
    VectorType as VectorType,
)
from flagmega.ir.types.base import IRType as IRType
from flagmega.ir.types.dim_expr import Dimension as Dimension
from flagmega.ir.types.dim_expr import dim as dim
from flagmega.ir.types.distributed_type import (
    SBP as SBP,
)
from flagmega.ir.types.distributed_type import (
    Placement as Placement,
)
from flagmega.ir.types.distributed_type import (
    SBPBroadCast as SBPBroadCast,
)
from flagmega.ir.types.distributed_type import (
    SBPExclusive as SBPExclusive,
)
from flagmega.ir.types.distributed_type import (
    SBPPartial as SBPPartial,
)
from flagmega.ir.types.quantized_type import QuantizedTensorType as QuantizedTensorType

# Passes construct a new immutable IRModule at every semantic boundary but
# deliberately retain the unchanged Node, SelectionPoint, ConstantRecipe and
# TIR objects.  Building the legacy canonical JSON through ``semantic_data``
# re-expanded those shared trees for every pass.  Cache only their encoded
# fragments by object identity: equal objects reconstructed from an edited
# checkpoint are encoded independently, and weak references prevent this
# compile-time acceleration from retaining obsolete IR.
_SEMANTIC_COMPONENT_JSON: dict[int, tuple[weakref.ReferenceType[Any], str]] = {}
_NATIVE_NODE_TO_DATA = Node.to_data
_NATIVE_RECIPE_TO_DATA = ConstantRecipe.to_data
_CANONICAL_JSON_ENCODER = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_json(value: Any) -> str:
    # JSONEncoder's options are immutable; encode/iterencode own their local
    # traversal state. Reusing it avoids constructing an encoder per scalar.
    return _CANONICAL_JSON_ENCODER.encode(value)


def _semantic_component_json(value: Any) -> str:
    if type(value) is Node and Node.to_data is _NATIVE_NODE_TO_DATA:
        return _semantic_identity_json(value, lambda: (
            '{"attrs":' + _semantic_mapping_json(value.attrs)
            + ',"effect":' + _semantic_component_json(value.effect)
            + ',"id":' + _canonical_json(value.id)
            + ',"inputs":' + _canonical_json(value.inputs)
            + ',"metadata":' + _semantic_mapping_json(value.metadata)
            + ',"op":' + _canonical_json(value.op)
            + ',"type":' + _semantic_component_json(value.type) + '}'
        ))
    if type(value) is ConstantRecipe and ConstantRecipe.to_data is _NATIVE_RECIPE_TO_DATA:
        return _semantic_identity_json(value, lambda: (
            '{"fingerprint":' + _canonical_json(value.fingerprint)
            + ',"id":' + _canonical_json(value.id)
            + ',"nodes":' + _semantic_array(value.nodes)
            + ',"outputs":' + _canonical_json(value.outputs) + '}'
        ))
    return _semantic_identity_json(value, lambda: _canonical_json(value.to_data()))


def _semantic_object_json(fields):
    return "{" + ",".join(_canonical_json(key) + ":" + fields[key] for key in sorted(fields)) + "}"


def _semantic_mapping_json(value: Mapping[str, Any]) -> str:
    if not value:
        return "{}"
    if not isinstance(value, _FrozenMapping):
        return _canonical_json(_to_data(value))
    return _semantic_identity_json(value, lambda: _semantic_object_json({
        str(key): _semantic_value_json(item) for key, item in value.items()
    }))


def _semantic_value_json(value):
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        return str(value)
    if type(value) in {str, float}:
        return _canonical_json(value)
    if isinstance(value, IRType):
        return '{"$ir_type":' + _semantic_component_json(value) + "}"
    if isinstance(value, Mapping):
        return _semantic_mapping_json(value)
    if isinstance(value, tuple):
        return "[" + ",".join(_semantic_value_json(item) for item in value) + "]"
    if isinstance(value, Enum):
        return _semantic_value_json(value.value)
    from flagmega.ir.fusion.model import Fusion
    if isinstance(value, Fusion):
        return '{"$fusion":' + _semantic_component_json(value) + "}"
    return _canonical_json(_to_data(value))


def _semantic_identity_json(value: Any, encode) -> str:
    identity = id(value)
    cached = _SEMANTIC_COMPONENT_JSON.get(identity)
    if cached is not None and cached[0]() is value:
        return cached[1]
    encoded = encode()

    def discard(reference: weakref.ReferenceType[Any], *, key: int = identity) -> None:
        current = _SEMANTIC_COMPONENT_JSON.get(key)
        if current is not None and current[0] is reference:
            _SEMANTIC_COMPONENT_JSON.pop(key, None)

    try:
        reference = weakref.ref(value, discard)
    except TypeError:
        # All current IR components are weak-referenceable dataclasses.  Keep
        # serialization correct if a future compact component uses slots.
        return encoded
    _SEMANTIC_COMPONENT_JSON[identity] = (reference, encoded)
    return encoded


def _semantic_array(values: Iterable[Any]) -> str:
    return "[" + ",".join(_semantic_component_json(value) for value in values) + "]"


def _semantic_payload(module: IRModule) -> str:
    """Encode exactly the canonical JSON previously produced by semantic_data.

    Keeping this byte-for-byte contract matters because editable checkpoints,
    selection plans, rdata caches and artifacts all use ``semantic_hash`` as a
    durable content identity.
    """

    fields = {
        "constant_recipes": _semantic_array(module.constant_recipes),
        "dialect": _canonical_json(module.dialect),
        "entry": _canonical_json(module.entry),
        "functions": _semantic_array(module.functions),
        "ir_version": _canonical_json(module.ir_version),
        "metadata": _semantic_mapping_json(module.metadata),
        "nodes": _semantic_array(module.nodes),
        "selection_points": _semantic_array(module.selection_points),
        "selections": _semantic_array(module.selections),
        "stage": _canonical_json(module.stage),
    }
    # Match semantic_data's backward-compatible omission of empty additive
    # fields.  json.dumps(sort_keys=True) orders the same top-level keys.
    if module.prim_functions:
        fields["prim_functions"] = _semantic_array(module.prim_functions)
    if module.kernel_definitions:
        fields["kernel_definitions"] = _semantic_array(module.kernel_definitions)
    if module.execution_functions:
        fields["execution_functions"] = _semantic_array(
            module.execution_functions
        )
    for name in ("heterogeneous_plans", "heterogeneous_programs"):
        if getattr(module, name):
            fields[name] = _semantic_array(getattr(module, name))
    return "{" + ",".join(
        _canonical_json(key) + ":" + fields[key]
        for key in sorted(fields)
    ) + "}"


class _EncodedSemanticChunk:
    __slots__ = ("encoder", "identities", "objects", "payload")

    def __init__(self, objects, identities):
        # Hold objects while their identity tokens are cached: recycled ids
        # cannot make a different component inherit an old encoded fragment.
        self.objects = objects
        self.identities = identities
        self.encoder = _semantic_component_json
        self.payload = ",".join(_semantic_component_json(value) for value in objects).encode("utf-8")


class _LocalGraphVerificationCache:
    """One local graph proof shared by immutable module replacements.

    This is an analysis holder, not semantic IR. It retains only the most
    recently verified node tuple, and dies with its owning module family.
    """

    def __init__(self):
        self.proof = None


class _SemanticHashCache:
    """Incrementally hash the unchanged canonical JSON byte stream.

    Immutable module replacements share this bounded working set: only the
    latest chunks for each sequence and one previous digest chain are kept.
    Component identity, rather than Python value equality, distinguishes JSON
    literals such as True and 1. The lock covers concurrent artifact readers.
    """

    def __init__(self):
        self.arrays = {}
        self.prefixes = ()
        self.lock = RLock()

    def _array(self, name, values):
        yield (name, "open"), b"["
        previous = self.arrays.get(name, ())
        chunks = []
        for ordinal, start in enumerate(range(0, len(values), 256)):
            objects = values[start:start + 256]
            identities = tuple(map(id, objects))
            chunk = previous[ordinal] if ordinal < len(previous) else None
            if (chunk is None or chunk.identities != identities
                    or chunk.encoder is not _semantic_component_json):
                chunk = _EncodedSemanticChunk(objects, identities)
            chunks.append(chunk)
            if ordinal:
                yield (name, ordinal, "comma"), b","
            yield (name, ordinal, chunk), chunk.payload
        self.arrays[name] = tuple(chunks)
        yield (name, "close"), b"]"

    def _fragments(self, module):
        arrays = {name: getattr(module, name) for name in (
            "constant_recipes", "functions", "nodes", "selection_points", "selections",
        )}
        for name in (
            "prim_functions", "kernel_definitions", "execution_functions",
            "heterogeneous_plans", "heterogeneous_programs",
        ):
            if getattr(module, name):
                arrays[name] = getattr(module, name)
        scalar = {name: getattr(module, name) for name in ("dialect", "entry", "ir_version", "stage")}
        names = sorted((*arrays, *scalar, "metadata"))
        for ordinal, name in enumerate(names):
            prefix = ("{" if ordinal == 0 else ",") + _canonical_json(name) + ":"
            yield (name, prefix), prefix.encode("utf-8")
            if name in arrays:
                yield from self._array(name, arrays[name])
            else:
                encoded = (_semantic_mapping_json(module.metadata) if name == "metadata"
                           else _canonical_json(scalar[name])).encode("utf-8")
                yield (name, encoded), encoded
        yield ("end",), b"}"

    def compute(self, module):
        with self.lock:
            digest = hashlib.sha256()
            prefixes = []
            matching = True
            for index, (key, payload) in enumerate(self._fragments(module)):
                if matching and index < len(self.prefixes) and self.prefixes[index][0] == key:
                    entry = self.prefixes[index]
                    digest = entry[1]
                    prefixes.append(entry)
                    continue
                if matching:
                    digest = digest.copy()
                    matching = False
                digest.update(payload)
                prefixes.append((key, digest.copy()))
            self.prefixes = tuple(prefixes)
            return digest.hexdigest()
