# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project compiler metadata and program ABIs into the serving descriptor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.ir import verify_buffer_plan

_SERVE_IR_METADATA_KEYS = (
    "architecture",
    "model_type",
    "vocab_size",
    "hidden_size",
    "context_length",
    "num_layers",
    "num_hidden_layers",
    "num_experts",
    "num_experts_per_tok",
    "numerical_contract",
    "target_capability",
    "launch_contract",
    "floating_point_contract",
    "expert_bank",
    "nvfp4_expert_cache",
    "nvfp4_extra_resident_experts",
    "nvfp4_dynamic_slots",
    "nvfp4_cache_victims",
    "host_token_embedding",
    "host_table_storage",
    "host_staging_tables",
    "checkpoint_provenance",
    "tokens_per_call",
    "rollback_slots",
    "prefill_kept_rows",
    "prefill_tap_window",
    "prefill_taps_only",
    "verify_external_head",
    "dflash_tap_layers",
    "dflash_head_key",
    "int8_head_weight_layout",
    "speculative_state_abi",
    "sm120_lazy_gdn_commit",
    "ple_layer_ids",
    "shape_bucket_binding",
    "kv_cache_config",
    "model_config",
    "generation_config",
)

_SERVE_KERNEL_FIELDS = (
    "symbol",
    "entry_symbol",
    "grid",
    "num_warps",
    "argument_bindings",
    "dynamic_argument_indices",
    "requires_grid_wide_sync",
    "program_kind",
    "launch_recipe",
    "dynamic_grid_expressions",
    "launch_pdl",
    "enable_static_shared",
    "maxnreg",
    "compile_options",
    "continuous_stream_contract",
    "stream_index",
    "fork_gather",
    "join_gather",
    "publish_gather_inputs",
    "fork_shared",
    "join_shared",
    "task_owner_partition",
    "expert_cache_phase",
    "expert_projection_phase",
    "calls",
    "call_path",
    "external_writes",
)

_SERVE_BINDING_KEYS = (
    "schema",
    "function",
    "signature",
    "pools",
    "arguments",
    "values",
    "dim_bounds",
    "external_dim_bindings",
    "runtime_dim_symbols",
)


def _sanitize_host_staging_tables(raw: Any) -> Any:
    """Strip build-host absolute file paths from host_staging_tables before export/comparison."""
    if not isinstance(raw, Mapping):
        return raw
    sanitized = dict(raw)
    sources = raw.get("sources")
    if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
        sanitized["sources"] = [{"index": i} for i in range(len(sources))]
    return sanitized


def _extract_serve_ir_and_plan(
    module: Any,
    *,
    zeroed_views: Mapping[str, Sequence[Sequence[int]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = verify_buffer_plan(module)
    entry_name = str(module.entry)
    entry_fn = module.function_map[entry_name]
    plan_fn = plan.function_map[entry_name]

    referenced_nodes = set(entry_fn.parameters) | set(entry_fn.outputs)
    for node_id, _ in (*plan_fn.parameters, *plan_fn.outputs):
        referenced_nodes.add(node_id)

    node_map_data = {}
    for node_id in sorted(referenced_nodes):
        node = module.node_map[node_id]
        node_map_data[str(node_id)] = {
            "op": str(node.op),
            "type": node.type.to_data(),
            "attrs": dict(node.attrs) if node.attrs else {},
        }

    metadata = {
        key: (
            _sanitize_host_staging_tables(module.metadata[key])
            if key == "host_staging_tables"
            else module.metadata[key]
        )
        for key in _SERVE_IR_METADATA_KEYS
        if key in module.metadata
    }

    serve_ir = {
        "entry": entry_name,
        "semantic_hash": str(module.semantic_hash),
        "dialect": str(module.dialect),
        "stage": str(module.stage),
        "metadata": metadata,
        "function_map": {
            entry_name: {
                "parameters": [str(p) for p in entry_fn.parameters],
                "outputs": [str(o) for o in entry_fn.outputs],
            }
        },
        "node_map": node_map_data,
    }

    external_buf_ids: set[str] = set()
    for _, bufs in (*plan_fn.parameters, *plan_fn.outputs):
        external_buf_ids.update(str(b) for b in bufs)
    external_buffers = {}
    for buf_id in sorted(external_buf_ids):
        buf = plan.buffer_map.get(buf_id)
        if buf is not None:
            from flagmega.ir.types import data_type_to_data

            external_buffers[buf_id] = {
                "dtype": data_type_to_data(buf.dtype),
                "nbytes": int(buf.physical_access_span.nbytes),
            }

    rdata_weights = []
    head_key = metadata.get("dflash_head_key")
    if isinstance(head_key, str) and head_key:
        from flagmega.ir.types import data_type_to_data

        wanted = {f"{head_key}.codes", f"{head_key}.scales"}
        for buf in plan.buffers:
            if buf.storage == "rdata" and buf.alias is None and buf.weight_key in wanted:
                rdata_weights.append({
                    "weight_key": str(buf.weight_key),
                    "storage": "rdata",
                    "alias": None,
                    "shape": [int(d) for d in buf.shape],
                    "strides": [int(s) for s in buf.strides],
                    "dtype": data_type_to_data(buf.dtype),
                    "offset": int(buf.offset),
                    "nbytes": int(buf.mem_span.nbytes),
                })

    serve_plan = {
        "alignment": int(plan.alignment),
        "default_workspace": str(plan.default_workspace),
        "function_map": {
            entry_name: {
                "parameters": [[str(node), [str(b) for b in bufs]] for node, bufs in plan_fn.parameters],
                "outputs": [[str(node), [str(b) for b in bufs]] for node, bufs in plan_fn.outputs],
            }
        },
        "memory_space_map": {
            str(name): {
                "kind": str(space.kind),
                "allocation_scope": str(space.allocation_scope.value),
                "supports_lifetime_reuse": bool(space.supports_lifetime_reuse),
            }
            for name, space in plan.memory_space_map.items()
        },
        "zeroed_views": {str(k): [[int(v[0]), int(v[1])] for v in vs] for k, vs in (zeroed_views or {}).items()},
        "external_buffers": external_buffers,
        **({"rdata_weights": rdata_weights} if rdata_weights else {}),
    }
    return serve_ir, serve_plan


def _strip_codegen_for_serve(
    codegen: Mapping[str, Any],
    runtime_facts: Mapping[str, Any],
) -> dict[str, Any]:
    binding = codegen.get("runtime_binding") or {}
    minimal_binding = {k: binding[k] for k in _SERVE_BINDING_KEYS if k in binding}

    resolved_kernels = runtime_facts.get("kernels") or ()
    raw_kernels = codegen.get("kernels")
    minimal_kernels = None
    if raw_kernels is not None:
        minimal_kernels = []
        for idx, spec in enumerate(raw_kernels):
            entry = {k: spec[k] for k in _SERVE_KERNEL_FIELDS if k in spec}
            if idx < len(resolved_kernels):
                entry.update(resolved_kernels[idx])
            minimal_kernels.append(entry)

    result: dict[str, Any] = {
        "kind": str(codegen.get("kind") or ""),
        "symbol": str(codegen.get("symbol") or ""),
        "num_warps": int(codegen.get("num_warps", 4)),
        "runtime_binding": minimal_binding,
    }
    for opt_key in (
        "kernel_program_schema",
        "dynamic_argument_indices",
        "grid",
        "block_threads",
        "launch_abi_version",
        "launch_admission",
        "launch_scratch",
        "grid_barrier_counter_slots",
        "distributed_entry",
        "library",
        "library_sha256",
        "source_sha256",
        "platform",
        "target_architecture",
        "cpp_programs",
        "cpp_counter_epoch_plan",
        "readonly_device_layout",
        "operator_profile",
        "function_offset_tables",
        "continuous_stream_contract",
        "host_tensor_descriptors",
        "persistent_window_resources",
        "device_window_storage",
        "distributed_device_dptr",
        "triton_readonly_device_layout",
        "warp_size",
        "signature_arguments",
        "native_runtime_dimensions",
    ):
        if opt_key in codegen:
            result[opt_key] = codegen[opt_key]
    if minimal_kernels is not None:
        result["kernels"] = minimal_kernels
    if "external_writes" in runtime_facts:
        result["external_writes"] = list(runtime_facts["external_writes"])
    if runtime_facts.get("bank_graph_split_plan") is not None:
        result["bank_graph_split_plan"] = runtime_facts["bank_graph_split_plan"]
    return result


__all__ = [
    "_SERVE_IR_METADATA_KEYS",
    "_extract_serve_ir_and_plan",
    "_sanitize_host_staging_tables",
    "_strip_codegen_for_serve",
]
