# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned data codecs for frozen schema dataclasses."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from types import UnionType
from typing import Union, get_args, get_origin, get_type_hints

from flagmega.errors import IRSchemaError


def versioned_schema(schema_id: str):
    if not isinstance(schema_id, str) or not schema_id:
        raise ValueError("A schema id must be a nonempty string.")

    def decorate(cls):
        if not is_dataclass(cls) or not cls.__dataclass_params__.frozen:
            raise TypeError("Versioned schemas require a frozen dataclass.")
        names = tuple(field.name for field in fields(cls) if field.init)
        if "schema" in names:
            raise TypeError("The schema key is reserved.")

        def to_data(self):
            return {"schema": schema_id, **{name: _encode(getattr(self, name)) for name in names}}

        @classmethod
        def from_data(target, data):
            if not isinstance(data, Mapping) or data.get("schema") != schema_id:
                raise IRSchemaError(f"Expected schema {schema_id!r}.")
            unknown = set(data).difference(names, ("schema",))
            if unknown:
                raise IRSchemaError(f"Unknown fields for {schema_id!r}: {sorted(unknown)}.")
            hints = get_type_hints(target)
            try:
                return target(**{name: _decode(data[name], hints[name]) for name in names if name in data})
            except (TypeError, ValueError, KeyError) as error:
                raise IRSchemaError(f"Invalid {schema_id!r} data: {error}") from error

        cls.schema_id = schema_id
        cls.to_data = to_data
        cls.from_data = from_data
        return cls

    return decorate


def _encode(value):
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_data"):
        return value.to_data()
    if isinstance(value, Mapping):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    return value


def _decode(value, annotation):
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, UnionType) and len(args) == 2 and type(None) in args:
        inner = next(arg for arg in args if arg is not type(None))
        return None if value is None else _decode(value, inner)
    if origin is tuple:
        item_types = (args[0],) * len(value) if len(args) == 2 and args[1] is Ellipsis else args
        return tuple(_decode(item, hint) for item, hint in zip(value, item_types, strict=True))
    if origin is list:
        return [_decode(item, args[0]) for item in value]
    if origin in (Mapping, dict):
        return {_decode(key, args[0]): _decode(item, args[1]) for key, item in value.items()}
    if hasattr(annotation, "from_data"):
        return annotation.from_data(value)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation(value)
    return value
