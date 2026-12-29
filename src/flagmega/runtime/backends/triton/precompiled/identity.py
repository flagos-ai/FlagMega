# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable binary bundle identity and direct kernel specialization."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.runtime.hal import active_device_hal, device_namespace


def active_cubin_recorder():
    return getattr(_STATE, "recorder", None)


PRECOMPILED_CUBIN_SCHEMA = "flagmega.precompiled-kernels/v1"

CUBIN_DIR_REL = "assets/cubins"

CUBIN_MANIFEST_NAME = "manifest.json"

CUBIN_BLOB_NAME = "kernels.bin"

HELPER_BUCKET_NAMESPACE = "__flagmega_helper__"

_DIRECT_LAUNCH_OPTION_KEYS = (
    "num_warps",
    "num_ctas",
    "num_stages",
    "maxnreg",
    "launch_pdl",
    "enable_static_shared",
    "enable_fp_fusion",
    "ptx_options",
)

_STATE = threading.local()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_function_offset_sha256(specs: Sequence[Mapping[str, Any]]) -> str:
    """Deterministic SHA-256 over validated function-offset table specs."""
    normalized = [
        {
            "name": str(spec["name"]),
            "dtype": str(spec["dtype"]),
            "values": [int(v) for v in spec["values"]],
            **(
                {
                    "linear_symbol": str(spec["linear_symbol"]),
                    "linear_strides": [int(v) for v in spec["linear_strides"]],
                }
                if "linear_strides" in spec
                else {}
            ),
        }
        for spec in specs
    ]
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(raw)


def artifact_semantic_hash_of(manifest: Mapping[str, Any]) -> str:
    """Return a stable non-empty semantic hash for single-bucket, v3 multi-bucket, and serve manifests."""
    for key in ("artifact_semantic_hash", "semantic_hash"):
        direct = manifest.get(key)
        if isinstance(direct, str) and direct:
            return direct
    buckets = manifest.get("buckets")
    if isinstance(buckets, Sequence) and buckets:
        anchor_id = str(manifest.get("anchor_bucket_id") or "")
        for item in buckets:
            if isinstance(item, Mapping) and str(item.get("id") or "") == anchor_id:
                anchor_hash = item.get("semantic_hash")
                if isinstance(anchor_hash, str) and anchor_hash:
                    return anchor_hash
        first = buckets[0]
        if isinstance(first, Mapping) and isinstance(first.get("semantic_hash"), str):
            return str(first["semantic_hash"])
    return ""


def _artifact_root(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.parent.name == "buckets" and (resolved.parent.parent / "artifact.json").is_file():
        return resolved.parent.parent
    return resolved


def cubin_bundle_dir(artifact: str | Path) -> Path:
    return _artifact_root(artifact) / CUBIN_DIR_REL


def _arg_kind(value: object) -> list[Any]:
    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", bool(value)]
    if isinstance(value, int):
        return ["int"]
    if isinstance(value, float):
        return ["float"]
    if callable(getattr(value, "data_ptr", None)):
        return ["ptr", str(getattr(value, "dtype", ""))]
    return ["other", type(value).__name__]


def _canonical_launch_options(launch_options: Mapping[str, object]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in _DIRECT_LAUNCH_OPTION_KEYS:
        if key in launch_options and launch_options[key] is not None:
            result[key] = launch_options[key]
    return result


def compute_direct_key(
    bucket_semantic_hash: str,
    symbol: str,
    arguments: Sequence[object],
    launch_options: Mapping[str, object],
) -> str:
    """Compute a Triton-independent lookup key for a kernel specialization."""
    payload = {
        "schema": PRECOMPILED_CUBIN_SCHEMA,
        "bucket": str(bucket_semantic_hash),
        "symbol": str(symbol),
        "arg_kinds": [_arg_kind(arg) for arg in arguments],
        "options": _canonical_launch_options(launch_options),
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _resolve_device_index(device: object) -> int:
    if device is None:
        try:
            import torch

            namespace = device_namespace(torch, device)
            if namespace is not None and namespace.is_available():
                return int(namespace.current_device())
        except Exception:
            pass
        return 0
    index = getattr(device, "index", None)
    if isinstance(index, int):
        return index
    text = str(device)
    if ":" in text:
        try:
            return int(text.rsplit(":", 1)[1])
        except ValueError:
            return 0
    return 0


def _kernel_symbol(kernel: Any) -> str:
    return str(
        getattr(kernel, "__name__", None)
        or getattr(getattr(kernel, "fn", None), "__name__", "kernel")
    )


def _extract_direct_abi(
    kernel: Any,
    signature: Mapping[str, Any],
    constexprs: Mapping[Any, Any],
    attrs: Mapping[Any, Any],
    binary_ext: str,
    *,
    device: object = None,
) -> dict[str, Any]:
    arg_names = tuple(getattr(kernel, "arg_names", ()))
    params: list[list[Any]] = []
    direct_supported = binary_ext == "cubin" and bool(arg_names)
    for idx, name in enumerate(arg_names):
        ty = signature.get(name)
        if ty is None or ty == "constexpr":
            continue
        if not isinstance(ty, str) or ty.startswith("tensordesc"):
            direct_supported = False
            continue
        params.append([idx, ty])
    hal = active_device_hal(device)
    if direct_supported and not hal.supports_direct_binary_param_types([(p[0], p[1]) for p in params]):
        direct_supported = False

    pointer_alignments: dict[str, int] = {}
    scalar_divisibilities: dict[str, int] = {}
    scalar_equals: dict[str, int] = {}
    for path, facts in attrs.items():
        if not isinstance(path, tuple) or len(path) != 1 or not isinstance(path[0], int):
            continue
        idx = path[0]
        if not 0 <= idx < len(arg_names):
            continue
        ty = signature.get(arg_names[idx], "")
        is_ptr = isinstance(ty, str) and ty.startswith("*")
        for fact_name, fact_val in facts:
            if fact_name == "tt.divisibility":
                target_map = pointer_alignments if is_ptr else scalar_divisibilities
                target_map[str(idx)] = max(target_map.get(str(idx), 1), int(fact_val))
            elif fact_name == "tt.equal_to" and not is_ptr:
                scalar_equals[str(idx)] = int(fact_val)

    constexpr_values: dict[str, Any] = {}
    for path, value in constexprs.items():
        if (
            isinstance(path, tuple)
            and len(path) == 1
            and isinstance(path[0], int)
            and (isinstance(value, (bool, int, float, str)) or value is None)
        ):
            constexpr_values[str(path[0])] = value

    return {
        "direct_supported": direct_supported,
        "params": params,
        "pointer_alignments": pointer_alignments,
        "scalar_divisibilities": scalar_divisibilities,
        "scalar_equals": scalar_equals,
        "constexpr_values": constexpr_values,
    }


def _direct_preconditions_met(
    entry: Mapping[str, Any],
    arguments: Sequence[object],
    *,
    device: object = None,
) -> bool:
    # A dispatch key groups Python integers across compiler specializations.
    # Skip a narrow binary before ctypes can truncate its scalar arguments.
    hal = active_device_hal(device)
    for index, ty in entry.get("params", ()):
        index = int(index)
        if index >= len(arguments) or not hal.direct_binary_integer_fits(ty, arguments[index]):
            return False
    for idx_str, alignment in entry.get("pointer_alignments", {}).items():
        idx = int(idx_str)
        align = int(alignment)
        if align <= 1 or idx >= len(arguments):
            continue
        arg = arguments[idx]
        getter = getattr(arg, "data_ptr", None)
        if not callable(getter) or int(getter()) % align != 0:
            return False
    for idx_str, divisor in entry.get("scalar_divisibilities", {}).items():
        idx = int(idx_str)
        div = int(divisor)
        if div <= 1 or idx >= len(arguments):
            continue
        arg = arguments[idx]
        if not isinstance(arg, int) or isinstance(arg, bool) or arg % div != 0:
            return False
    for idx_str, expected in entry.get("scalar_equals", {}).items():
        idx = int(idx_str)
        if idx >= len(arguments) or arguments[idx] != expected:
            return False
    for idx_str, expected in entry.get("constexpr_values", {}).items():
        idx = int(idx_str)
        if idx < len(arguments) and arguments[idx] != expected:
            return False
    return True


def _kernel_specialization(
    kernel: Any,
    arguments: Sequence[object],
    launch_options: Mapping[str, object],
) -> tuple[str, Any, Any, str, Mapping[str, Any], Mapping[Any, Any], Mapping[Any, Any]] | None:
    """Build a portable (key, ASTSource, backend, symbol, sig, consts, attrs) tuple."""
    if not (hasattr(kernel, "device_caches") and hasattr(kernel, "_pack_args")):
        return None
    from triton import knobs
    from triton.runtime.driver import driver

    kwargs = dict(launch_options)
    kwargs["debug"] = kwargs.get("debug", getattr(kernel, "debug", False)) or knobs.runtime.debug
    kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    try:
        from triton.runtime import _flagprism
    except ImportError:
        _flagprism = None
    if _flagprism is not None and hasattr(_flagprism, "apply_compile_options"):
        _flagprism.apply_compile_options(kwargs)

    device = driver.active.get_current_device()
    _, _, target, backend, binder = kernel.device_caches[device]
    if not (hasattr(kernel, "ASTSource") and hasattr(kernel, "CompiledKernel")):
        return None
    bound_args, specialization, options = binder(*arguments, **kwargs)
    options, signature, constexprs, attrs = kernel._pack_args(backend, kwargs, bound_args, specialization, options)
    src = kernel.ASTSource(fn=kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    symbol = _kernel_symbol(kernel)
    key_payload = {
        "schema": PRECOMPILED_CUBIN_SCHEMA,
        "symbol": symbol,
        "src_hash": src.hash(),
        "target": str(target),
        "options": options.hash(),
    }
    key = _sha256_bytes(json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return key, src, backend, symbol, signature, constexprs, attrs


class DirectCubinKernelProxy:
    """Triton-free kernel handle substituting for an exec'd JITFunction when direct binaries exist."""

    is_direct_cubin_proxy = True

    def __init__(
        self,
        symbol: str,
        *,
        bucket_semantic_hash: str,
        arg_names: Sequence[str] = (),
        launch_contract_sha256: str = "",
        function_offset_tables_sha256: str = "",
    ) -> None:
        self.__name__ = str(symbol)
        self.fn = self
        self.bucket_semantic_hash = str(bucket_semantic_hash)
        self.arg_names = tuple(str(name) for name in arg_names)
        self.launch_contract_sha256 = str(launch_contract_sha256)
        self.function_offset_tables_sha256 = str(function_offset_tables_sha256)
        self.flagmega_cold_stage: tuple[Any, ...] | None = None
