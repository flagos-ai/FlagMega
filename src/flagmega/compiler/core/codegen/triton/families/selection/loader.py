# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified declarative TOML loader for Triton/FTT implementation catalogs."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from flagmega.abi.programs.shared_pipeline import bound_transfer_pipeline_to_shared_memory
from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation, TritonImplementationModel
from flagmega.contracts.hardware_model import CatalogConfig, HardwareModel, KernelImplementationSpec
from flagmega.contracts.shared_workspace import align_shared_workspaces
from flagmega.errors import CodegenError
from flagmega.ir import tensor_type
from flagmega.ir.tir import (
    TIRAuxiliaryConsumerContract,
    TIRSharedWorkspaceDescriptor,
    TIRTransferPipelineChannel,
    TIRTransferPipelineContract,
)

_PORTABLE_TOML = Path(__file__).resolve().parents[2] / "portable.toml"
PLATFORM_TEMPLATED_FP8_MMA = (("block_fp8", "mma"), ("matmul_glu", "mma"))


def _resolve_placeholder(value, env: Mapping[str, object]):
    if isinstance(value, str) and value.startswith("$"):
        key = value[1:]
        if key in env:
            return env[key]
    if isinstance(value, list):
        return [_resolve_placeholder(v, env) for v in value]
    if isinstance(value, tuple):
        return tuple(_resolve_placeholder(v, env) for v in value)
    if isinstance(value, Mapping):
        return {k: _resolve_placeholder(v, env) for k, v in value.items()}
    return value


def _normalize_contract_value(value):
    if isinstance(value, list):
        return tuple(_normalize_contract_value(v) for v in value)
    if isinstance(value, Mapping):
        return {k: _normalize_contract_value(v) for k, v in value.items()}
    return value


def _build_workspace(raw: Mapping[str, object], env: Mapping[str, object]) -> TIRSharedWorkspaceDescriptor:
    data = _resolve_placeholder(dict(raw), env)
    shape = tuple(int(dim) for dim in data["shape"])
    return TIRSharedWorkspaceDescriptor(
        str(data["name"]),
        tensor_type(str(data["dtype"]), shape),
        int(data["alignment_bytes"]),
        matrix_compatible=bool(data.get("matrix_compatible", False)),
    )


def _build_transfer_pipeline(raw: Mapping[str, object], env: Mapping[str, object]) -> TIRTransferPipelineContract:
    data = _resolve_placeholder(dict(raw), env)
    channels = tuple(
        TIRTransferPipelineChannel(
            str(ch["name"]),
            source_argument_indices=tuple(int(i) for i in ch["source_argument_indices"]),
            shared_workspace_indices=tuple(int(i) for i in ch["shared_workspace_indices"]),
            source_alignment_bytes=int(ch["source_alignment_bytes"]),
        )
        for ch in data["channels"]
    )
    aux_raw = data.get("auxiliary_consumer")
    aux = (
        None
        if aux_raw is None
        else TIRAuxiliaryConsumerContract(
            channel_indices=tuple(int(i) for i in aux_raw["channel_indices"]),
            consumer_shared_workspace_indices=tuple(int(i) for i in aux_raw["consumer_shared_workspace_indices"]),
        )
    )
    return TIRTransferPipelineContract(
        channels,
        consumer_shared_workspace_indices=tuple(int(i) for i in data.get("consumer_shared_workspace_indices", ())),
        auxiliary_consumer=aux,
        capacity=None if data.get("capacity") is None else int(data["capacity"]),
        producer_read_argument_indices=tuple(int(i) for i in data.get("producer_read_argument_indices", ())),
    )


def _when_matches(when: Mapping[str, object], env: Mapping[str, object]) -> bool:
    for key, expected in when.items():
        if key == "flag":
            if not bool(env.get(str(expected), False)):
                return False
        elif key.endswith("_ne"):
            attr = key[:-3]
            if env.get(attr) == expected:
                return False
        else:
            if env.get(key) != expected:
                return False
    return True


def _spec_to_implementation(
    spec: KernelImplementationSpec, env: Mapping[str, object], *, default_backend: str | None = None,
) -> TritonImplementation:
    params = _resolve_placeholder(dict(spec.parameters), env)
    contract = _normalize_contract_value(_resolve_placeholder(spec.contract_dict(), env))
    facts = _normalize_contract_value(_resolve_placeholder(dict(spec.facts), env))
    if default_backend is not None and "required_codegen_backend" not in facts and not spec.parameters:
        facts["required_codegen_backend"] = default_backend
    if facts.get("host_tensor_descriptor") and params.get("descriptor_kind") != "table":
        arguments = {"dense_matmul": ("rhs",), "dense_matmul_glu": ("gate_weight", "up_weight")}.get(spec.family)
        if arguments is not None and "canonical_global_arguments" not in facts:
            facts["canonical_global_arguments"] = arguments
    workspaces = align_shared_workspaces(tuple(_build_workspace(w, env) for w in spec.shared_workspaces))
    pipeline = None if spec.transfer_pipeline is None else _build_transfer_pipeline(spec.transfer_pipeline, env)
    return TritonImplementation(
        spec.id,
        spec.family,
        spec.variant,
        params,
        contract,
        spec.requires,
        facts,
        workspaces,
        pipeline,
        priority=spec.priority,
    )


def _expand_grid(grid: Mapping[str, object], env: Mapping[str, object]) -> tuple[TritonImplementation, ...]:
    when = grid.get("when")
    if isinstance(when, Mapping) and not _when_matches(when, env):
        return ()
    if grid.get("kind") != "split_n_gemv":
        raise CodegenError(f"Unknown declarative implementation grid kind {grid.get('kind')!r}.")
    out: list[TritonImplementation] = []
    for dtype in grid["dtypes"]:
        for transpose_b in grid["transpose_b_values"]:
            suffix = "" if dtype == "float32" else f"_{dtype}"
            if not transpose_b:
                suffix += "_kn"
            output_dtype = {"required_output_dtype": dtype} if dtype == "float32" else {}
            contract = {
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
                "required_input_dtype": dtype,
                **output_dtype,
                "transpose_b": bool(transpose_b),
                "supports_task_launch_recipe": True,
                "requires_dynamic_mesh": True,
            }
            for tile_n, block_k, warps, evict in product(
                grid["tiles"], grid["block_ks"], grid["warps"], grid["evicts"],
            ):
                ev_suffix = "_ev" if evict else ""
                impl_id = f"tir.dense_matmul.split_n_gemv{suffix}_tn{tile_n}_bk{block_k}_w{warps}{ev_suffix}"
                out.append(
                    TritonImplementation(
                        impl_id,
                        "dense_matmul",
                        "split_n_gemv",
                        {
                            "tile_n": tile_n,
                            "block_k": block_k,
                            "compute_num_warps": warps,
                            **({"exact_num_warps": warps} if warps < 4 else {}),
                            **({"eviction_policy": "evict_first"} if evict else {}),
                        },
                        {**contract, "requires_full_reduction_tiles": True} if block_k > 512 else contract,
                        facts={"portable_triton": True, "required_codegen_backend": "triton"},
                    )
                )
    return tuple(out)


_CATALOG_LIST_KEYS = (
    "implementations",
    "ordinary_decode_implementations",
    "ordinary_decode_grids",
    "shared_templates",
    "template_recipes",
)


@cache
def _load_portable_doc() -> dict:
    from flagmega.compiler.ops import iter_op_codegen_catalog_paths

    with _PORTABLE_TOML.open("rb") as source:
        merged = dict(tomllib.load(source))
    for key in _CATALOG_LIST_KEYS:
        merged[key] = list(merged.get(key, ()))
    for catalog_path in iter_op_codegen_catalog_paths():
        with catalog_path.open("rb") as source:
            fragment = tomllib.load(source)
        for key in _CATALOG_LIST_KEYS:
            items = fragment.get(key)
            if items:
                merged[key].extend(items)
    return merged


@cache
def portable_triton_implementation_model() -> TritonImplementationModel:
    """Load the declarative portable Triton implementation model from portable.toml."""
    doc = _load_portable_doc()
    specs = tuple(KernelImplementationSpec(**entry) for entry in doc.get("implementations", ()))
    impls = tuple(_spec_to_implementation(spec, {}) for spec in specs)
    return TritonImplementationModel(impls, name=str(doc.get("name", "portable/v1")))


@cache
def ordinary_portable_implementation_model() -> TritonImplementationModel:
    """Load portable + ordinary decode implementations from portable.toml."""
    base = portable_triton_implementation_model()
    doc = _load_portable_doc()
    extra_specs = tuple(KernelImplementationSpec(**entry) for entry in doc.get("ordinary_decode_implementations", ()))
    extra = tuple(_spec_to_implementation(spec, {}) for spec in extra_specs)
    grids = tuple(impl for grid in doc.get("ordinary_decode_grids", ()) for impl in _expand_grid(grid, {}))
    return replace(base, implementations=(*base.implementations, *grids, *extra), use_cost_model=True)


def _cap_warps(impl: TritonImplementation, max_warps: int) -> TritonImplementation | None:
    params = dict(impl.parameters)
    producer = params.get("producer_warps")
    consumer = params.get("consumer_warps")
    if (producer is not None or consumer is not None) and ((producer or 0) + (consumer or 0) > max_warps):
        return None
    warps = params.get("compute_num_warps")
    if warps is not None and warps > max_warps:
        params["compute_num_warps"] = max_warps
        return replace(impl, parameters=params)
    return impl


def _runtime_env(
    hardware: HardwareModel, capability, runtime_overrides: Mapping[str, object] | None,
) -> dict[str, object]:
    unit_count = hardware.compute.count or 0
    env: dict[str, object] = {
        "vector_core_num": getattr(capability, "vector_core_num", unit_count * 2),
        "cube_core_num": getattr(capability, "cube_core_num", unit_count),
        "hopper_decode": bool(hardware.catalog.bounded_accurate_trig),
        "qkv_pipeline_stages": 2,
        "qkv_block_n": 16,
        "qkv_block_n_x16": 256,
    }
    if runtime_overrides:
        env.update(runtime_overrides)
        if "qkv_block_n" in runtime_overrides:
            env["qkv_block_n_x16"] = int(runtime_overrides["qkv_block_n"]) * 16
    return env


def _apply_overrides(impl: TritonImplementation, cfg: CatalogConfig, env: Mapping[str, object]) -> TritonImplementation:
    if impl.id in cfg.override_requires_empty:
        impl = replace(impl, requires=())
    if impl.family in cfg.override_facts:
        impl = replace(impl, facts={**impl.facts, **cfg.override_facts[impl.family]})
    if impl.id in cfg.override_contract:
        impl = replace(impl, contract={**impl.contract, **cfg.override_contract[impl.id]})
    if impl.id in cfg.override_parameters:
        impl = replace(impl, parameters={**impl.parameters, **cfg.override_parameters[impl.id]})
    if cfg.bounded_accurate_trig and env.get("hopper_decode", True) and impl.family == "rotary_embedding":
        impl = replace(impl, parameters={**impl.parameters, "bounded_accurate_trig": True})
    return impl


def _is_excluded(
    impl: TritonImplementation, cfg: CatalogConfig, hardware: HardwareModel, capability,
    cpp_template_available, triton_registry,
) -> bool:
    if (any(impl.facts.get(flag) for flag in cfg.exclude_facts)
            or impl.variant in cfg.exclude_variants
            or (cfg.exclude_shared_workspaces and impl.shared_workspaces)
            or (cfg.exclude_transfer_pipeline and impl.transfer_pipeline is not None)):
        return True
    if cfg.filter_by_capability and capability is not None and not capability.supports(impl.requires):
        return True
    if (cfg.noncooperative_env and os.environ.get(cfg.noncooperative_env) == "1"
            and {"cooperative_grid", "grid_sync"} & set(impl.requires)):
        return True
    if cfg.filter_by_triton_template and triton_registry is not None:
        from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec
        try:
            triton_registry.resolve(KernelTemplateSpec(impl.family, impl.variant, hardware.vendor, hardware.arch))
        except CodegenError:
            return True
    if cfg.filter_by_cpp_template and cpp_template_available is not None:
        arch = getattr(capability, "arch", hardware.arch)
        if not cpp_template_available(impl.family, impl.variant, hardware.vendor, arch):
            return True
    return False


def _filter_and_adapt(
    impl: TritonImplementation,
    cfg: CatalogConfig,
    hardware: HardwareModel,
    capability,
    cpp_template_available,
    triton_registry,
    env: Mapping[str, object],
) -> TritonImplementation | None:
    impl = _apply_overrides(impl, cfg, env)
    if _is_excluded(impl, cfg, hardware, capability, cpp_template_available, triton_registry):
        return None
    if cfg.cap_warps_to_hardware:
        max_warps = getattr(capability, "max_warps_per_block", None) or cfg.max_warps_fallback or 4
        impl = _cap_warps(impl, max_warps)
        if impl is None:
            return None
    if cfg.bound_transfer_pipeline and capability is not None:
        impl = bound_transfer_pipeline_to_shared_memory(impl, capability)
    return impl


_TARGET_CATALOG_CACHE: dict[tuple, TritonImplementationModel] = {}


def load_target_catalog(
    hardware: HardwareModel,
    *,
    capability=None,
    cpp_template_available=None,
    runtime_overrides: Mapping[str, object] | None = None,
    base_model: TritonImplementationModel | None = None,
) -> TritonImplementationModel:
    """Unified generic loader for every target catalog from HardwareModel TOML."""
    if base_model is None:
        overrides_key = tuple(sorted((runtime_overrides or {}).items()))
        key = (id(hardware), capability, overrides_key, cpp_template_available)
        try:
            cached = _TARGET_CATALOG_CACHE.get(key)
        except TypeError:
            cached = None
        else:
            if cached is not None:
                return cached
            built = _build_target_catalog(
                hardware,
                capability=capability,
                cpp_template_available=cpp_template_available,
                runtime_overrides=runtime_overrides,
                base_model=None,
            )
            _TARGET_CATALOG_CACHE[key] = built
            return built
    return _build_target_catalog(
        hardware,
        capability=capability,
        cpp_template_available=cpp_template_available,
        runtime_overrides=runtime_overrides,
        base_model=base_model,
    )


def _build_target_catalog(
    hardware: HardwareModel,
    *,
    capability=None,
    cpp_template_available=None,
    runtime_overrides: Mapping[str, object] | None = None,
    base_model: TritonImplementationModel | None = None,
) -> TritonImplementationModel:
    cfg = hardware.catalog
    env = _runtime_env(hardware, capability, runtime_overrides)
    if base_model is not None:
        base_impls = list(base_model.implementations)
        use_cost_model = base_model.use_cost_model or cfg.use_cost_model
    elif cfg.include_ordinary_decode:
        base = ordinary_portable_implementation_model()
        base_impls = list(base.implementations)
        use_cost_model = True
    elif cfg.inherit_portable:
        base = portable_triton_implementation_model()
        base_impls = list(base.implementations)
        use_cost_model = cfg.use_cost_model
    else:
        base_impls = []
        use_cost_model = cfg.use_cost_model

    if cfg.allow_ids:
        allowed = set(cfg.allow_ids)
        base_impls = [impl for impl in base_impls if impl.id in allowed]

    extra_impls = [
        _spec_to_implementation(spec, env, default_backend="triton" if hardware.default_backend == "triton" else None)
        for spec in hardware.implementations
        if _when_matches(spec.when, env)
    ]
    grid_impls = [impl for grid in cfg.grids for impl in _expand_grid(grid, env)]
    if env.get("enable_qkv_pipeline"):
        extra_impls = [
            replace(impl, priority=500)
            if impl.id == "tir.qkv_parallel_linear.packed_gemv_async_smem_pipeline" else impl
            for impl in extra_impls
        ]

    triton_registry = None
    if cfg.filter_by_triton_template:
        from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry
        triton_registry = TritonTemplateRegistry()

    combined_by_id: dict[str, TritonImplementation] = {}
    for impl in (*base_impls, *grid_impls, *extra_impls):
        adapted = _filter_and_adapt(impl, cfg, hardware, capability, cpp_template_available, triton_registry, env)
        if adapted is not None:
            combined_by_id[adapted.id] = adapted

    for native_id in cfg.extra_native_ids:
        base_entry = combined_by_id.get(native_id)
        if base_entry is not None:
            native_entry = replace(
                base_entry,
                id=f"{base_entry.id}_native",
                requires=(),
                contract={**base_entry.contract, "native_weight_encoding": True},
                priority=base_entry.priority + 10,
            )
            combined_by_id[native_entry.id] = native_entry

    name = cfg.name or f"{hardware.target_name}/v1"
    return TritonImplementationModel(
        tuple(combined_by_id.values()),
        name=name,
        use_cost_model=use_cost_model,
    )


def without_untemplated_fp8_mma(
    model: TritonImplementationModel, platform: str, architecture: str, registry=None,
) -> TritonImplementationModel:
    """Drop FP8 MMA variants with no Triton template on this platform."""
    from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec

    if registry is None:
        from flagmega.compiler.core.codegen.triton import tir_package
        registry = tir_package.TritonTemplateRegistry()
    dropped = set()
    for implementation in model.implementations:
        if (implementation.family, implementation.variant) not in PLATFORM_TEMPLATED_FP8_MMA:
            continue
        try:
            registry.resolve(KernelTemplateSpec(implementation.family, implementation.variant, platform, architecture))
        except CodegenError:
            dropped.add(implementation.id)
    if not dropped:
        return model
    return replace(
        model,
        implementations=tuple(value for value in model.implementations if value.id not in dropped),
    )


__all__ = [
    "PLATFORM_TEMPLATED_FP8_MMA",
    "load_target_catalog",
    "ordinary_portable_implementation_model",
    "portable_triton_implementation_model",
    "without_untemplated_fp8_mma",
]
