# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch resource validation."""


from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    runtime_dimension_arguments,
)
from flagmega.errors import ArtifactError


def verify_launch_resources(codegen, abi, *, backend):
    """Compare the manifest's root launch geometry and signature to the typed plan."""
    from flagmega.abi.programs.validation import _verify_cpp_root_threads, verify_runtime_binding

    launch = abi.package_plan["launch"]
    for key in ("grid", "num_warps"):
        expected = plain_package_value(launch[key])
        actual = codegen.get(key)
        if key == "grid":
            if (not isinstance(actual, (tuple, list)) or not all(type(axis) is int for axis in actual)
                    or list(actual) != expected):
                raise ArtifactError("Executable grid differs from the typed TIR package plan.")
        elif (backend == "triton" or key in codegen) and (type(actual) is not int or actual != expected):
            raise ArtifactError("Executable num_warps differs from the typed TIR package plan.")
    if codegen.get("symbol") != abi.launch_contract.get("entry"):
        raise ArtifactError("Executable entry symbol differs from the typed TIR launch contract.")
    binding = abi.runtime_bindings[abi.entry]
    verify_runtime_binding(codegen.get("runtime_binding"), binding)
    if backend == "cpp":
        _verify_cpp_root_threads(codegen, abi)
        if runtime_dimension_arguments(binding):
            _verify_root_signature(codegen, binding, device_context=False)
        return
    warp_size = abi.capability_snapshot.get("warp_size")
    if "block_threads" in codegen and (
            type(warp_size) is not int or type(codegen["block_threads"]) is not int
            or codegen["block_threads"] != launch["num_warps"] * warp_size):
        raise ArtifactError("Executable block_threads differs from the typed TIR package plan.")
    mesh = abi.launch_contract.get("grid_mesh") or {}
    device_context = any(
        size > 1 and level in {"c", "d"}
        for size, level in zip(mesh.get("hierarchy", ()), mesh.get("hierarchy_levels", ""), strict=True)
    )
    _verify_root_signature(codegen, binding, device_context=device_context)


def _verify_root_signature(codegen, binding, *, device_context):
    source_root_views = tuple(codegen.get("source_root_views", ()))
    typed_storages = {str(view["storage"]) for view in source_root_views}
    typed_pool_names = {
        str(pool["name"]) for pool in binding.get("pools", ())
        if str(pool["storage"]) in typed_storages
    }
    root = [str(name) for name in binding["signature"] if str(name) not in typed_pool_names]
    runtime_binding = codegen.get("runtime_binding", {})
    binding_views = tuple(runtime_binding.get("source_root_views", ()))
    if source_root_views != binding_views:
        raise ArtifactError("Source root views differ from the typed runtime binding.")
    root.extend(str(view["name"]) for view in source_root_views)
    if bool(codegen.get("distributed_device_dptr")) != device_context:
        raise ArtifactError("Executable device context differs from the typed TIR launch contract.")
    if device_context and "device_dptr" not in root:
        root.append("device_dptr")
    if codegen.get("counter_slots") and "_flagmega_counters" not in root:
        root.append("_flagmega_counters")
    handles = (DEVICE_CONTEXT_ARGUMENTS if codegen.get("device_context_abi") == "runtime-handles/v2"
               else DEVICE_CONTEXT_HANDLES)
    physical = [part for name in root for part in (handles if name == "device_dptr" else (name,))]
    descriptors = codegen.get("host_tensor_descriptor_specs", ())
    tables = codegen.get("function_offset_tables", ())
    dimensions = tuple(runtime_dimension_arguments(binding).values())
    signature = [*physical, *(spec["name"] for spec in descriptors), *(table["name"] for table in tables), *dimensions]
    if list(codegen["signature_arguments"]) != signature:
        raise ArtifactError("Executable signature_arguments differs from its typed runtime binding.")
    external = {arg["name"] for arg in binding["arguments"]}
    expected = [*range(len(external)), *(len(physical) + i for i, desc in enumerate(descriptors)
                                       if desc["source"] in external),
                *range(len(signature) - len(dimensions), len(signature))]
    dynamic = codegen["dynamic_argument_indices"]
    if not isinstance(dynamic, (tuple, list)) or any(type(i) is not int for i in dynamic) or list(dynamic) != expected:
        raise ArtifactError("Executable dynamic_argument_indices differs from its typed runtime binding.")
