# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind native program argument slots and track scratch leases."""

import threading
import weakref

from flagmega.abi.native.program_abi import SCALAR_TAGS, ArgTag, runtime_dimension_values, slot, validate_slots
from flagmega.errors import RuntimeContractError
from flagmega.ir.types.dim_expr import Dimension, evaluate_dim


def _pointer(value):
    if not callable(getattr(value, 'data_ptr', None)):
        raise RuntimeContractError('Native pointer requires a physical tensor root.')
    address = value.data_ptr()
    nbytes = value.numel() * value.element_size()
    if type(address) is not int or type(nbytes) is not int or address <= 0 or nbytes < 0:
        raise RuntimeContractError('Invalid native tensor root metadata.')
    return address, nbytes


def bind_slots(bindings, roots, signature, output):
    if len(bindings) != len(signature) or len(output) != len(signature):
        raise RuntimeContractError('Native binding count mismatch.')
    dims = {}
    if any("runtime_dim_bounds" in formal for formal in signature):
        dims = runtime_dimension_values(
            (roots[binding["source"]] if "runtime_dim_bounds" in formal else None
             for binding, formal in zip(bindings, signature, strict=True)), signature,
        )
    for i, (binding, formal) in enumerate(zip(bindings, signature, strict=True)):
        kind = binding.get("kind")
        fields = {
            "argument": {"kind", "source"},
            "pointer": {"kind", "source", "dtype", "byte_offset", "scope_stride_bytes"},
            "immediate": {"kind", "dtype", "value"},
            "scalar_argument": {"kind", "source", "dtype", "add"},
        }
        if kind not in fields or set(binding) - fields[kind]:
            raise RuntimeContractError("Unknown native binding schema/fields.")
        if kind in {"immediate", "scalar_argument"} and SCALAR_TAGS.get(binding.get("dtype")) != formal["tag"]:
            raise RuntimeContractError("Native binding scalar dtype differs from signature tag.")
        if kind == "pointer" and (
            type(binding.get("scope_stride_bytes", 0)) is not int or binding.get("scope_stride_bytes", 0) < 0
        ):
            raise RuntimeContractError("Invalid native pointer scope stride.")
        if kind == "immediate":
            value = binding["value"]
        else:
            source = binding.get('source')
            if type(source) is not int or not 0 <= source < len(roots):
                raise RuntimeContractError('Native binding root index is invalid.')
            value = roots[source]
        if formal['tag'] == ArgTag.POINTER:
            if kind not in {'argument', 'pointer'}:
                raise RuntimeContractError('Native pointer needs a root-addressable binding.')
            address, nbytes = _pointer(value)
            offset = binding.get('byte_offset', 0)
            required = formal.get('min_nbytes', 1)
            if "min_nbytes_expression" in formal:
                required = evaluate_dim(Dimension.from_data(formal["min_nbytes_expression"]), dims)
            alignment = formal.get('alignment', 1)
            if (type(offset) is not int or offset < 0 or offset + required > nbytes or
                    (address + offset) % alignment):
                raise RuntimeContractError('Native pointer binding exceeds its root span/alignment.')
            value = address + offset
        elif kind not in {'argument', 'immediate', 'scalar_argument'}:
            raise RuntimeContractError('Native scalar cannot read a device pointer.')
        elif kind == 'scalar_argument' and binding.get('add', 0):
            if type(value) not in (int, float) or type(binding['add']) not in (int, float):
                raise RuntimeContractError('Native scalar arithmetic requires host immediate operands.')
            value += binding['add']
        output[i] = slot(formal['tag'], value)
    validate_slots(output, signature)


_epoch_registry_lock = threading.Lock()


_epoch_scratch_leases = weakref.WeakValueDictionary()


_epoch_pending_holds = {}


