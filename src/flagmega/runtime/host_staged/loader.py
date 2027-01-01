# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-staged artifact loaders and entry-ABI registration."""

from __future__ import annotations

from flagmega.artifacts.core.types import VerifiedCppProgramBundle
from flagmega.errors import ArtifactError
from flagmega.ir import DType, RefType, TensorType, logical_type, tensor_type
from flagmega.ir.schemas.host_staging import host_staging_state_count
from flagmega.ir.schemas.states.gdn import GDN_UPDATES_REF
from flagmega.ir.schemas.states.speculative_verify import GDN_TRACE_LAYOUT, split_verify_trace
from flagmega.runtime.core.registry import register_package_loader
from flagmega.runtime.programs.multi_bucket_loader import register_multi_bucket_specialization


def is_host_staged_decode_entry(ir_module) -> bool:
    function = ir_module.function_map[ir_module.entry]
    bank = ir_module.metadata.get("expert_bank")
    internal = set()
    if bank is not None:
        from flagmega.ir.bufferization.memory_pool import ExpertBank

        internal = ExpertBank.from_data(bank).roots.keys() - {"stage_base"}
    params = tuple(ir_module.node_map[node].type for node in function.parameters if node not in internal)
    outputs = tuple(ir_module.node_map[node].type for node in function.outputs)
    embedding = ir_module.metadata.get("host_token_embedding") is not None
    tokens = int(ir_module.metadata.get("tokens_per_call") or 1)
    slots = int(ir_module.metadata.get("rollback_slots", tokens - 1))
    rows = 1 if tokens > 1 and not slots else tokens
    if slots:
        if (len(params) <= slots + 1 or getattr(params[-1], "name", None) != GDN_UPDATES_REF
                or any(value != params[1] for value in params[-slots - 1:-1])):
            return False
        params = params[:-slots - 1]
    kept = ir_module.metadata.get("prefill_kept_rows")
    if kept:
        rows_type, padding = (logical_type(value) for value in params[-2:])
        if (slots or rows_type != tensor_type(DType.INT32, (kept,)) or not isinstance(padding, TensorType)
                or padding.dtype != DType.FLOAT32 or padding.rank != 2 or padding.shape[0].fixed_value != tokens):
            return False
        params = params[:-2]
    state_count = host_staging_state_count(ir_module.metadata)
    param_base, out_base = 1 + state_count, 2 + state_count
    ple_end = len(params) - embedding
    table_count, extra = divmod(ple_end - param_base, 2)
    history_end = out_base + table_count
    aux_count = 2 if "dflash_tap_layers" in ir_module.metadata else 0
    if table_count < 0 or not (table_count or embedding) or extra:
        return False
    if tokens > 1:
        extra_outputs = len(outputs) - history_end - slots - (table_count if slots else 0) - 1
        if extra_outputs not in (0, 1):
            return False
        outputs = outputs[:history_end]
    elif len(outputs) != history_end + aux_count:
        return False
    gdn, *caches = params[1:param_base]
    plain_gdn = split_verify_trace(gdn, GDN_TRACE_LAYOUT)[0] if isinstance(gdn, RefType) else gdn
    logits = logical_type(outputs[0])
    token = tensor_type(DType.INT32, (tokens,))
    ids = logical_type(params[0])
    host_staging_prefill = (
        tokens == 1 and aux_count == 2 and isinstance(ids, TensorType) and ids.dtype == DType.INT32
        and ids.rank == 1 and ids.shape[0].minimum is not None and ids.shape[0].minimum >= 2
        and not ids.shape[0].is_fixed
    )
    return (
        (ids == token or host_staging_prefill) and logical_type(outputs[1]) == tensor_type(DType.INT32, (rows,))
        and isinstance(logits, TensorType) and logits.rank == 2
        and logits.shape[0].is_fixed and logits.shape[0].fixed_value == rows
        and isinstance(plain_gdn, RefType)
        and {name for name, field in plain_gdn.fields if isinstance(field, TensorType)} == {"convolution", "recurrent"}
        and len(plain_gdn.fields) == 2
        and all(isinstance(cache, RefType) and cache.name == "paged_attention_kv_cache" for cache in caches)
        and outputs[2:out_base] == params[1:param_base]
        and all(isinstance(logical_type(value), TensorType) for value in (*params[param_base:], *outputs[out_base:]))
        and tuple(map(logical_type, params[param_base + 1:ple_end:2]))
        == tuple(map(logical_type, outputs[out_base:history_end]))
    )


def load_host_staged_cpp_bundle(
    artifact,
    manifest,
    module,
    package,
    packages,
    resolve_hal,
    *,
    create_runtime,
    device=None,
    shared_rdata=None,
    diagnostic_resources=None,
    frozen_native=None,
    trust_verified: bool = False,
):
    if any(value is not None for value in (shared_rdata, diagnostic_resources, frozen_native)):
        raise ArtifactError("C++ serve bundles own their shared pools and program contracts.")
    if "host_staging" not in manifest:
        raise ArtifactError("C++ multi-program serve bundles currently require host-staged decode/prefill entries.")
    from flagmega.runtime.host_staged.cpp_bundle import HostStagedCppBundleRuntime

    shared_host = {"host_staging": manifest["host_staging"]}
    children = tuple(
        (
            program.tokens,
            create_runtime(
                artifact,
                {**program.manifest, **shared_host},
                program.module,
                None,
                packages,
                resolve_hal,
                trust_verified=trust_verified,
            ),
        )
        for program in package.programs
    )
    leading_nbytes = int(manifest["shared_leading_rdata"]["nbytes"])
    result = HostStagedCppBundleRuntime(
        artifact, manifest, module, children, leading_nbytes=leading_nbytes,
    )
    if trust_verified:
        result._trust_verified = True
    return result.load(device) if device is not None else result


def load_host_staged_multi_bucket(
    artifact,
    manifest,
    module,
    package,
    packages,
    resolve_hal,
    *,
    create_runtime,
    device=None,
    trust_verified: bool = False,
):
    from flagmega.runtime.backends.triton.precompiled import artifact_semantic_hash_of
    from flagmega.runtime.host_staged.multi_bucket import HostStagedMultiBucketRuntime

    shared = {"rdata": manifest["shared_readonly"]}
    for key in ("host_staging", "expert_bank"):
        if key in manifest:
            shared[key] = manifest[key]
    root_hash = artifact_semantic_hash_of(manifest)
    host_adapter_id = next(
        (bucket.spec.id for bucket in package.buckets if bucket.spec.ranges.get("tokens") == (1, 1)),
        manifest["anchor_bucket_id"],
    )
    children = tuple(
        (
            bucket.spec,
            create_runtime(
                artifact,
                {**bucket.manifest, **shared},
                bucket.module,
                bucket.package,
                packages,
                resolve_hal,
                multi_bucket=bucket.spec.id != host_adapter_id,
                trust_verified=trust_verified,
                root_semantic_hash=root_hash,
            ),
        )
        for bucket in package.buckets
    )
    result = HostStagedMultiBucketRuntime(artifact, manifest, module, package.abi, children)
    if trust_verified:
        result._trust_verified = True
    return result.load(device) if device is not None else result


def _match_host_staged_entry(ir_module):
    if is_host_staged_decode_entry(ir_module):
        from flagmega.runtime.host_staged.decode_entry import HostStagedDecodeEntry

        return HostStagedDecodeEntry
    return None


def register_host_staged_entry() -> None:
    from flagmega.runtime.entries.entry_adapters import register_triton_entry_adapter
    from flagmega.runtime.entries.entry_selection import register_entry_matcher
    from flagmega.runtime.host_staged.decode_entry import (
        GeneratedHostStagedDecodeModule,
        HostStagedDecodeEntry,
    )

    register_entry_matcher(_match_host_staged_entry)
    register_triton_entry_adapter(HostStagedDecodeEntry, GeneratedHostStagedDecodeModule)


def register_host_staged_loaders() -> None:
    register_package_loader(VerifiedCppProgramBundle, load_host_staged_cpp_bundle)
    register_multi_bucket_specialization(
        lambda manifest, _package: "host_staging" in manifest,
        load_host_staged_multi_bucket,
    )
    register_host_staged_entry()


__all__ = [
    "is_host_staged_decode_entry",
    "load_host_staged_cpp_bundle",
    "load_host_staged_multi_bucket",
    "register_host_staged_entry",
    "register_host_staged_loaders",
]
