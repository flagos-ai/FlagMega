# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed aliases for TsingMicro TX81 byte pools."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import CodegenError

_DTYPE_ITEMSIZE = {
    "bool": 1, "uint8": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "bfloat16": 2, "float16": 2, "float32": 4, "float64": 8, "float8_e4m3fn": 1,
}


def _argument_name(pool_name: str, dtype: str) -> str:
    if dtype not in _DTYPE_ITEMSIZE:
        raise CodegenError(f"Unsupported TX81 source root dtype {dtype!r}.")
    return f"{pool_name}__{dtype}"


def collect_source_roots(bindings: Mapping[str, Mapping[str, object]]) -> tuple[dict[str, object], ...]:
    """Collect typed pointer roots for every pooled storage/dtype pair."""
    pools = {}
    for binding in bindings.values():
        for pool in binding.get("pools", ()):
            if isinstance(pool, Mapping):
                pools.setdefault(str(pool["storage"]), pool)
    pairs: set[tuple[str, str]] = set()

    def visit(value) -> None:
        if isinstance(value, Mapping):
            storage = value.get("storage")
            dtype = value.get("scalar_dtype")
            if (
                value.get("pooled") is True
                and isinstance(storage, str)
                and isinstance(dtype, str)
                and storage in pools
            ):
                if dtype not in _DTYPE_ITEMSIZE:
                    raise CodegenError(f"TX81 pooled buffer uses unsupported dtype {dtype!r}.")
                pairs.add((storage, dtype))
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for binding in bindings.values():
        visit(binding.get("call_abi", {}))
    return tuple(
        {
            "name": _argument_name(str(pools[storage]["name"]), dtype),
            "storage": storage,
            "pool_name": str(pools[storage]["name"]),
            "dtype": dtype,
            "itemsize": _DTYPE_ITEMSIZE[dtype],
            "nbytes": int(pools[storage]["nbytes"]),
        }
        for storage, dtype in sorted(pairs)
    )


def materialize_source_roots(torch, pool_values: Mapping[str, object], views) -> tuple[object, ...]:
    """Create zero-copy framework tensor views over the physical byte pools."""
    torch_dtypes = {name: getattr(torch, name) for name in _DTYPE_ITEMSIZE if hasattr(torch, name)}
    result = []
    for view in views:
        storage = str(view["storage"])
        pool_name = str(view["pool_name"])
        dtype = str(view["dtype"])
        itemsize = _DTYPE_ITEMSIZE.get(dtype)
        try:
            pool = pool_values[pool_name]
        except KeyError as error:
            raise CodegenError(f"TX81 source root has no physical pool {storage!r}.") from error
        required = int(view["nbytes"])
        torch_dtype = torch_dtypes.get(dtype)
        if (
            itemsize is None
            or torch_dtype is None
            or not isinstance(pool, torch.Tensor)
            or pool.dtype != torch.uint8
            or pool.ndim != 1
            or not pool.is_contiguous()
            or required < 0
            or required % itemsize
            or pool.numel() < required
        ):
            raise CodegenError(f"TX81 source root for {storage}/{dtype} has an invalid byte pool.")
        alias = pool[:required].view(torch_dtype)
        if alias.data_ptr() != pool.data_ptr():
            raise CodegenError(f"TX81 source root for {storage}/{dtype} copied its pool storage.")
        result.append(alias)
    return tuple(result)


__all__ = ["collect_source_roots", "materialize_source_roots"]
