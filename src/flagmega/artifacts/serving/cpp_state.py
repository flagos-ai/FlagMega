# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check that native prefill and decode use the same sequence state contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from flagmega.artifacts.serve_manifest import (
    _plain_json,
)
from flagmega.artifacts.serving.serve_program import (
    _sanitize_host_staging_tables,
)
from flagmega.errors import ArtifactError
from flagmega.ir import (
    RefType,
    TensorType,
)

_SHARED_CPP_BUNDLE_METADATA_KEYS = (
    "architecture",
    "model_type",
    "vocab_size",
    "hidden_size",
    "context_length",
    "num_layers",
    "num_hidden_layers",
    "num_experts",
    "num_experts_per_tok",
    "ple_layer_ids",
    "kv_cache_config",
    "host_token_embedding",
    "host_table_storage",
    "host_staging_tables",
)


def _extract_program_state_signature(module: Any, tokens: int, prog_id: str) -> dict[str, Any]:
    entry = module.function_map.get(module.entry)
    if entry is None or not entry.parameters or not entry.outputs:
        raise ArtifactError(f"Program {prog_id!r} entry signature is missing parameters or outputs.")
    first_type = module.node_map[entry.parameters[0]].type
    first_shape = getattr(first_type, "shape", ())
    first_fixed = getattr(first_shape[0], "fixed_value", None) if first_shape else None
    if len(first_shape) != 1 or first_fixed != tokens:
        raise ArtifactError(
            f"Program {prog_id!r} input_ids shape does not match declared token count T={tokens}."
        )
    ref_params: list[RefType] = []
    ple_rows: list[tuple[Any, tuple[Any, ...]]] = []
    ple_history: list[tuple[Any, tuple[Any, ...]]] = []
    for pid in entry.parameters[1:]:
        ptype = module.node_map[pid].type
        if isinstance(ptype, RefType):
            ref_params.append(ptype)
        elif isinstance(ptype, TensorType) and str(pid).startswith("ple_rows_"):
            if not ptype.shape or getattr(ptype.shape[0], "fixed_value", None) != tokens:
                raise ArtifactError(
                    f"Program {prog_id!r} host-staged input {pid!r} leading extent must equal T={tokens}."
                )
            ple_rows.append((ptype.dtype, ptype.shape[1:]))
        elif isinstance(ptype, TensorType) and str(pid).startswith("ple_history_"):
            ple_history.append((ptype.dtype, ptype.shape))
    out_type = module.node_map[entry.outputs[0]].type
    out_sig = (getattr(out_type, "dtype", None), getattr(out_type, "shape", ()))
    return {
        "input_dtype": getattr(first_type, "dtype", None),
        "ref_params": tuple(ref_params),
        "ple_rows": tuple(ple_rows),
        "ple_history": tuple(ple_history),
        "output": out_sig,
    }

def _validate_cpp_bundle_compatibility(
    decode_module: Any,
    prog_module: Any,
    prog_id: str,
    prog_tokens: int,
    *,
    decode_manifest: Mapping[str, Any] | None = None,
    prog_manifest: Mapping[str, Any] | None = None,
) -> None:
    decode_meta = getattr(decode_module, "metadata", {}) or {}
    prog_meta = getattr(prog_module, "metadata", {}) or {}
    for key in _SHARED_CPP_BUNDLE_METADATA_KEYS:
        d_val = decode_meta.get(key)
        p_val = prog_meta.get(key)
        if key == "host_staging_tables":
            d_val = _sanitize_host_staging_tables(d_val)
            p_val = _sanitize_host_staging_tables(p_val)
        # An existing bundle has JSON lists where a compiled module has frozen tuples.
        if (key in decode_meta or key in prog_meta) and _plain_json(d_val) != _plain_json(p_val):
            raise ArtifactError(
                f"Program {prog_id!r} metadata {key!r} ({p_val!r}) "
                f"disagrees with decode program ({d_val!r})."
            )
    if "tokens_per_call" in prog_meta and int(prog_meta["tokens_per_call"]) != prog_tokens:
        raise ArtifactError(
            f"Program {prog_id!r} metadata tokens_per_call={prog_meta['tokens_per_call']!r} "
            f"disagrees with T={prog_tokens}."
        )
    ctx_len = prog_meta.get("context_length")
    if isinstance(ctx_len, int) and prog_tokens > ctx_len:
        raise ArtifactError(
            f"Program {prog_id!r} token count T={prog_tokens} exceeds context_length={ctx_len}."
        )
    if (
        decode_manifest is not None
        and prog_manifest is not None
        and decode_manifest.get("host_staging") != prog_manifest.get("host_staging")
    ):
        raise ArtifactError(f"Program {prog_id!r} host_staging manifest differs from decode program.")

    decode_sig = _extract_program_state_signature(decode_module, 1, "decode")
    prog_sig = _extract_program_state_signature(prog_module, prog_tokens, prog_id)
    for field in ("input_dtype", "ref_params", "ple_rows", "ple_history", "output"):
        if decode_sig[field] != prog_sig[field]:
            raise ArtifactError(
                f"Program {prog_id!r} state/IO ABI {field!r} is incompatible with decode program."
            )
