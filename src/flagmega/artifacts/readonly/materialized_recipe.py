# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve and validate materialized source recipe provenance and immutable handles."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from flagmega.abi.package.materialization_contract import (
    MATERIALIZATION_CONTRACT_SCHEMA,
    MATERIALIZATION_OP_VERSIONS,
    MaterializationContract,
    current_materialization_contract,
)
from flagmega.artifacts.core.verification import file_identity
from flagmega.errors import ArtifactError
from flagmega.ir import DistributedType, VectorType, launch_chip_count, verify_buffer_plan
from flagmega.ir.ops.core import get_definition
from flagmega.ir.schemas.constant_recipe import _plain
from flagmega.ir.schemas.pinned_readonly import is_readonly_view as _aliases_rdata_owner
from flagmega.ir.types import data_type_to_data
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import sharded_view_error

SCHEMA = "flagmega.materialized-output-source/v1"

_ANNOTATIONS = frozenset(
    [
        "source_location",
        "consumer",
        "input_index",
        "realization",
        "source_type",
        "target_type",
        "callee",
        "introduced_by",
        "parameter_index",
        "vectorization_internal",
        "vectorization_role",
        "vectorization_root",
        "distributed_candidate",
        "distributed_placement",
        "distributed_reason",
        "lifted_constant_from_function",
        "prepared_from_vectorization",
        "selected_vector_axes",
        "selected_vector_lanes",
        "selected_vectorization",
        "vector_axes",
        "vector_lanes",
        "vectorization_attrs",
        "vectorization_candidate",
        "vectorization_inputs",
        "vectorization_rule",
        "vectorized_from",
        "rewritten_by",
    ]
)

_TOKEN = object()


class _FrozenDict(dict):
    def _deny(self, *args, **kwargs):
        raise ArtifactError("Materialized source metadata is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _deny

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return {k: deepcopy(v, memo) for k, v in self.items()}


class _FrozenList(list):
    def _deny(self, *args, **kwargs):
        raise ArtifactError("Materialized source metadata is immutable")

    __setitem__ = __delitem__ = append = clear = extend = insert = pop = remove = reverse = sort = __iadd__ = (
        __imul__
    ) = _deny

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return [deepcopy(v, memo) for v in self]


def _freeze(value):
    if isinstance(value, dict):
        return _FrozenDict((k, _freeze(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return _FrozenList(_freeze(v) for v in value)
    return value


def require(condition, message: str) -> None:
    if not condition:
        raise ArtifactError("Materialized source: " + message)


class VerifiedMaterializedSource:
    """Created only after verifying lineage, typed closure, and source identity."""

    def __init__(self, token, *, path, identity, table, graph, owners, checkpoint_identity):
        require(token is _TOKEN, "use verify_materialized_source factory")
        self.path = Path(path)
        self.identity = tuple(identity)
        self.table = _freeze(table)
        self.graph = graph
        self.owners = tuple(owners)
        self.checkpoint_identity = _freeze(checkpoint_identity)
        self._proofs = {}
        self._sealed = True

    def __setattr__(self, name, value):
        require(not getattr(self, "_sealed", False), "verified source object is immutable")
        object.__setattr__(self, name, value)

    def source_file_digest(self, path):
        require(
            Path(path) == self.path
            and file_identity(self.path) == self.identity
            and not self.path.stat().st_mode & 0o222,
            "source version changed or writable",
        )
        return self.table["index"]["sha256"]


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_pinned_json(pin):
    path = Path(pin["path"])
    require(path.suffix == ".json", "only JSON metadata may be opened as evidence")
    raw = path.read_bytes()
    require(
        len(raw) == pin["nbytes"] and hashlib.sha256(raw).hexdigest() == pin["sha256"],
        "metadata evidence pin changed: " + str(path),
    )
    return json.loads(raw)


def numerical_contract(root=None) -> dict[str, object]:
    if root is None:
        return current_materialization_contract().to_data()

    root = Path(root)
    declarations = tuple(
        path
        for base in (root / "compiler" / "core" / "evaluator", root / "compiler" / "evaluator", root / "evaluator")
        if base.is_dir()
        for path in base.rglob("materialization_contract.py")
    )
    require(len(declarations) == 1, "historical numerical definitions differ")
    (declaration,) = declarations
    fields = {
        "MATERIALIZATION_CONTRACT_SCHEMA",
        "MATERIALIZATION_WRITER_VERSION",
        "MATERIALIZATION_OP_VERSIONS",
        "MATERIALIZATION_SCALAR_DTYPES",
    }
    try:
        tree = ast.parse(declaration.read_text(encoding="utf-8"))
        values = {}
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in fields:
                require(node.target.id not in values, "historical numerical definitions differ")
                values[node.target.id] = ast.literal_eval(node.value)
        require(
            values["MATERIALIZATION_CONTRACT_SCHEMA"] == MATERIALIZATION_CONTRACT_SCHEMA,
            "historical numerical definitions differ",
        )
        return MaterializationContract(
            values["MATERIALIZATION_CONTRACT_SCHEMA"],
            sys.byteorder,
            values["MATERIALIZATION_WRITER_VERSION"],
            values["MATERIALIZATION_OP_VERSIONS"],
            values["MATERIALIZATION_SCALAR_DTYPES"],
        ).to_data()
    except (OSError, SyntaxError, KeyError, TypeError, ValueError) as error:
        raise ArtifactError("Materialized source: historical numerical definitions differ") from error


def _verify_numerical_contract(recorded: object) -> None:
    current = current_materialization_contract()
    require(
        isinstance(recorded, Mapping)
        and recorded.get("schema") == MATERIALIZATION_CONTRACT_SCHEMA
        and recorded == current.to_data(),
        "numerical implementation contract changed",
    )


def _literal(node):
    attrs = _plain(node.attrs)
    if node.op == "builtin.splat_const":
        value = attrs["value"]
        dtype = tensor_of(node.type).dtype
        scalar = dtype.elem_type if isinstance(dtype, VectorType) else dtype
        formats = {"float32": "<f", "float64": "<d", "float16": "<e", "int32": "<i", "int64": "<q", "uint8": "<B"}
        require(
            scalar.value in formats and isinstance(value, (int, float)) and math.isfinite(value),
            "unsupported literal storage bits",
        )
        attrs["value"] = {"storage_bits": struct.pack(formats[scalar.value], value).hex(), "dtype": scalar.value}
    return attrs


def _dense_type(t):
    tensor = tensor_of(t)
    require(all(d.is_fixed and d.fixed_value > 0 for d in tensor.shape), "dynamic/empty tensor")
    require(
        tensor.layout.tag == "dense" and not tensor.layout.order and not tensor.layout.strides,
        "noncanonical logical layout",
    )
    if isinstance(t, DistributedType):
        require(t.partial is None and t.exclusive is None, "partial or exclusive value")
    return tensor


class RecipeGraph:
    """One typed/effect/signature pass over the shared recipe DAG."""

    def __init__(self, recipes):
        self.recipes = tuple(recipes)
        self.nodes = {}
        self.output_recipe = {}
        self.exact = {}
        self.logical = {}
        self.views = {}
        self.data = []
        for recipe in self.recipes:
            self.data.append(recipe.to_data())
            for node in recipe.nodes:
                if node.id in self.nodes:
                    require(self.nodes[node.id] == node, "conflicting shared node")
                    continue
                require(node.op in MATERIALIZATION_OP_VERSIONS, "unsupported op " + node.op)
                require(set(node.metadata) <= _ANNOTATIONS, "unknown execution metadata")
                require(not any(k in node.attrs for k in ("ops", "fused_ops")), "fused op attrs")
                require(all(x in self.nodes for x in node.inputs), "unclosed or reordered dependency")
                inputs = tuple(self.nodes[x] for x in node.inputs)
                definition = get_definition(node.op)
                require(node.effect.to_data() == {"kind": "pure", "resource": None}, "non-pure effect")
                require(definition.infer_effect(inputs, node.attrs) == node.effect, "inferred effect differs")
                tensor = _dense_type(node.type)
                for source in inputs:
                    _dense_type(source.type)
                if node.op not in {"builtin.weight", "builtin.splat_const"}:
                    require(
                        definition.numpy_materializable or node.op == "math.vectorized_binary",
                        "unsupported materializer contract",
                    )
                    require(definition.infer_call_type(inputs, node.attrs) == node.type, "inferred result type differs")
                if node.op == "math.vectorized_binary":
                    require(
                        set(node.attrs) <= {"binary_op", "lhs_pack", "rhs_pack"}
                        and node.attrs["binary_op"] in {"add", "mul"},
                        "unsupported arithmetic contract",
                    )
                    require(
                        all(
                            set(node.attrs[k]) == {"axes", "lanes"} for k in ("lhs_pack", "rhs_pack") if k in node.attrs
                        ),
                        "unsupported arithmetic packing",
                    )
                attrs = _literal(node)
                provenance = _plain(node.metadata.get("source_location")) if node.op == "builtin.weight" else None
                typed = {
                    "op": node.op, "attrs": attrs, "type": node.type.to_data(),
                    "effect": node.effect.to_data(), "weight_provenance": provenance,
                }
                self.exact[node.id] = digest({**typed, "inputs": [self.exact[x] for x in node.inputs]})
                rules = tuple(v for x in node.inputs for v in self.views[x])
                if node.op == "distributed.sharded_view":
                    require(len(inputs) == 1 and set(node.attrs) == {"new_type"}, "unrecognized view attrs")
                    require(
                        tensor_of(inputs[0].type) == tensor
                        and node.attrs["new_type"] == node.type
                        and sharded_view_error(inputs[0].type, node.type) is None,
                        "nonidentity full logical view",
                    )
                    self.logical[node.id] = self.logical[node.inputs[0]]
                    rules += (node.id,)
                else:
                    if node.op == "tensors.bitcast":
                        source = tensor_of(inputs[0].type)

                        def scalar(t):
                            return t.dtype.elem_type if isinstance(t.dtype, VectorType) else t.dtype

                        require(scalar(source) == scalar(tensor), "bitcast changes scalar storage dtype")
                        typed = {**typed, "type": tensor.to_data()}
                    self.logical[node.id] = digest({**typed, "inputs": [self.logical[x] for x in node.inputs]})
                self.views[node.id] = tuple(dict.fromkeys(rules))
                self.nodes[node.id] = node
            for output in recipe.outputs:
                require(output in self.nodes and output not in self.output_recipe, "missing or repeated recipe output")
                self.output_recipe[output] = recipe
        self.data = _freeze(self.data)
        for name in ("nodes", "output_recipe", "exact", "logical", "views"):
            setattr(self, name, MappingProxyType(getattr(self, name)))
        self._sealed = True

    def __setattr__(self, name, value):
        require(not getattr(self, "_sealed", False), "typed recipe graph is immutable")
        object.__setattr__(self, name, value)


def physical(buffer):
    require(
        buffer.storage == "rdata"
        and buffer.alias is None
        and buffer.field is None
        and not buffer.fused_weight_keys
        and buffer.rdata_group is None,
        "not a complete readonly owner",
    )
    require(
        buffer.distributed_storage_kind.value == "canonical_global"
        and buffer.distributed_backing_type is None
        and buffer.component_stride_bytes == 0
        and not buffer.offset_bindings,
        "unsupported distributed storage",
    )
    strides = [math.prod(buffer.shape[i + 1 :]) for i in range(len(buffer.shape))]
    require(
        list(buffer.strides) == strides and buffer.nbytes == math.prod(buffer.shape) * buffer.dtype.itemsize,
        "non-dense physical bytes",
    )
    require(buffer.offset >= 0 and buffer.offset % buffer.alignment == 0, "misaligned owner")
    if buffer.distributed_type is not None:
        _dense_type(buffer.distributed_type)
    return {
        "dtype": data_type_to_data(buffer.dtype),
        "shape": list(buffer.shape),
        "strides": strides,
        "nbytes": buffer.nbytes,
        "alignment": buffer.alignment,
        "storage_kind": "canonical_global",
        "backing_type": None,
        "component_stride_bytes": 0,
    }


def module_owners(module):
    plan = verify_buffer_plan(module)
    require(launch_chip_count(module) == 1, "multiple chips")
    owners = sorted(
        (b for b in plan.buffers if b.storage == "rdata" and not _aliases_rdata_owner(b)),
        key=lambda b: (b.offset, b.id),
    )
    end = 0
    for b in owners:
        physical(b)
        require(b.offset >= end and b.offset + b.nbytes <= plan.rdata_bytes, "overlap or out of bounds owner")
        end = b.offset + b.nbytes
    return plan, owners


__all__ = [
    "SCHEMA",
    "RecipeGraph",
    "VerifiedMaterializedSource",
    "_ANNOTATIONS",
    "_TOKEN",
    "_dense_type",
    "_freeze",
    "_verify_numerical_contract",
    "digest",
    "module_owners",
    "numerical_contract",
    "physical",
    "read_pinned_json",
    "require",
]
