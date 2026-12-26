# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Refresh compiler-generated code while validating readonly storage."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.abi.package.launch_attestation import (
    DIGEST_FIELD,
    SECTION_NAME,
    launch_identity,
)
from flagmega.artifacts.host_staging import (
    verify_host_staging_abi,
)
from flagmega.artifacts.manifest import (
    module_abi,
    parse_sections,
    record_section,
    require_sections,
    resolve_artifact_path,
    section_map,
    write_json_atomic,
)
from flagmega.artifacts.multi_bucket import (
    bucket_abi_facts,
    bucket_path,
    verify_external_shape_contract,
)
from flagmega.artifacts.rdata import verify_rdata
from flagmega.artifacts.reader import (
    ARTIFACT_VERSION as ARTIFACT_VERSION,
)
from flagmega.artifacts.reader import (
    ARTIFACT_VERSION_V3,
    _read_artifact,
    verify_executable,
)
from flagmega.artifacts.reader import (
    load_artifact as load_artifact,
)
from flagmega.contracts.codegen import (
    CodegenBackend,
    CodegenRenderRequest,
)
from flagmega.errors import ArtifactError, IRSchemaError
from flagmega.ir import (
    IRModule,
    KernelDefinition,
    companion_suffix,
    emit_module,
    load_module,
    verify_module,
)
from flagmega.ir.core.model import _to_data

if TYPE_CHECKING:
    from flagmega.diagnostics import Dumper


def refresh_artifact_codegen(
    path: str | Path, *, dumper: Dumper | None = None, backend: CodegenBackend | None = None,
    kernel_rewrite: Callable[[IRModule], Sequence[KernelDefinition]] | None = None,
    target: str | None = None,
    input_ir: str | Path | None = None,
) -> Path:
    """Re-render kernels while retaining the artifact's closed readonly snapshot.

    Readonly bytes and their integrity descriptors are retained verbatim.
    Payload checking remains at the runtime mapping boundary, as for ordinary
    metadata loads. An optional rewrite may change kernel dispatch attributes
    and schedules; graph, constants, buffer signatures, effects and workspaces
    stay fixed. Such an edit publishes a new verified IR checkpoint as well.
    A replacement bufferized IR can change transient allocations and launch
    boundaries if it retains the verified readonly data contract.
    The caller owns publication to this directory; readers can keep using the
    old source while a new content-addressed source is staged and the manifest
    is replaced atomically.
    """
    from flagmega.artifacts.module import (
        _record_codegen_sections,
        _registered_codegen_backend,
        _write_launch_abi,
        _write_package_abi,
    )

    artifact = Path(path).resolve()
    manifest_path = artifact / "artifact.json"
    before = manifest_path.read_bytes() if manifest_path.is_file() else None
    if before is None:
        manifest, module = load_artifact(artifact, verify_rdata_payload=False, backend=backend)
        package = None
    else:
        manifest, module, package = _read_artifact(artifact, verify_rdata_payload=False, backend=backend)
    version = manifest.get("flagmega_artifact_version")
    if manifest.get("status") != "executable" or version not in (ARTIFACT_VERSION, ARTIFACT_VERSION_V3):
        raise ArtifactError("Codegen refresh requires a current executable artifact.")
    if target is not None and target != manifest["target"]:
        raise ArtifactError(f"Codegen refresh target {target!r} differs from the artifact target.")
    backend = _registered_codegen_backend(str(manifest["codegen_backend"]), backend)
    if version == ARTIFACT_VERSION_V3:
        return _refresh_triton_buckets(artifact, manifest, package, backend, dumper, before,
                                       input_ir=input_ir, kernel_rewrite=kernel_rewrite)
    validate_refresh = getattr(backend, "validate_refresh", None)
    if validate_refresh is not None:
        validate_refresh(manifest)
    previous_codegen = set(backend.required_sections(manifest)) | {"codegen.source", SECTION_NAME}
    original_hash = module.semantic_hash
    if input_ir is not None:
        if kernel_rewrite is not None:
            raise ArtifactError("Codegen refresh accepts either an IR checkpoint or a kernel rewrite.")
        replacement = load_module(input_ir, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
        _verify_refresh_readonly(artifact, manifest, module, replacement)
        module = replacement
    if kernel_rewrite is not None:
        module = _rewrite_refresh_kernels(module, kernel_rewrite)
    with tempfile.TemporaryDirectory(prefix=".flagmega-codegen-", dir=artifact) as staging:
        staging = Path(staging)
        replacement_sections = {}
        if module.semantic_hash != original_hash:
            final_ir = emit_module(module, staging / f"final-{module.semantic_hash}.py")
            for file, name, kind in ((final_ir, "ir.python", "ir.python/v1"),
                                     (final_ir.with_suffix(companion_suffix(module)), "ir.text", "ir.text/v1")):
                destination = resolve_artifact_path(artifact, f"ir/{file.name}")
                os.replace(file, destination)
                replacement_sections[name] = record_section(artifact, destination, name=name, kind=kind).to_data()
            manifest = {**manifest, "semantic_hash": module.semantic_hash, "abi": module_abi(module),
                        "metadata": _to_data(module.metadata),
                        "selections": [record.to_data() for record in module.selections],
                        "final_ir": replacement_sections["ir.python"]["path"],
                        "final_text": replacement_sections["ir.text"]["path"]}
        if module.semantic_hash != original_hash:
            abi_section = _write_package_abi(
                artifact, module, backend, relative=f"package_abi-{module.semantic_hash}.json",
            )
            if abi_section is not None:
                replacement_sections["abi.package"] = abi_section.to_data()
                manifest = {**manifest, "package_abi": "abi.package"}
        codegen, extra_sections = backend.refresh_artifact(artifact, manifest, module, dumper=dumper)
        for section in _record_codegen_sections(artifact, backend, codegen, extra_sections):
            replacement_sections[section.name] = section.to_data()
        launch_section = _write_launch_abi(
            artifact, module, codegen, relative=f"program_abi-{codegen['source_sha256']}.json",
        )
        if launch_section is not None:
            replacement_sections[SECTION_NAME] = launch_section.to_data()
        sections = {value["name"]: value for value in manifest["sections"] if value["name"] not in previous_codegen}
        sections.update(replacement_sections)
        updated = {**manifest, "codegen": codegen, "sections": list(sections.values())}
        by_name = section_map(parse_sections(updated["sections"]))
        require_sections(by_name, {"codegen.source": backend.source_section_kind})
        require_sections(by_name, backend.required_sections(updated))
        verify_executable(artifact, updated, module, backend.name, by_name, backend)
        if manifest_path.read_bytes() != before:
            raise ArtifactError("Artifact manifest changed during codegen refresh; refusing to overwrite it.")
        write_json_atomic(manifest_path, updated)
    return artifact

def _rewrite_refresh_kernels(module, kernel_rewrite):
    try:
        definitions = tuple(kernel_rewrite(module))
        originals = {value.name: value for value in module.kernel_definitions}
        if (len(definitions) != len(originals) or {value.name for value in definitions} != set(originals)):
            raise ArtifactError("Kernel rewrite must preserve the complete kernel ABI.")
        for value in definitions:
            old = originals[value.name]
            expected = replace(old, dispatch=replace(old.dispatch, microkernel=value.dispatch.microkernel,
                                                     semantic_attrs=value.dispatch.semantic_attrs))
            if (value != expected
                    or value.dispatch.microkernel.shared_workspaces != old.dispatch.microkernel.shared_workspaces
                    or value.dispatch.microkernel.transfer_pipeline != old.dispatch.microkernel.transfer_pipeline):
                raise ArtifactError("Kernel rewrite must preserve kernel signatures, effects and workspace ABI.")
        return verify_module(replace(module, kernel_definitions=definitions))
    except IRSchemaError as error:
        raise ArtifactError(f"Kernel rewrite violates the verified kernel signature/ABI: {error}") from error

def _refresh_triton_buckets(artifact, manifest, package, backend, dumper, before, *, input_ir, kernel_rewrite):
    from flagmega.artifacts.metadata.bucket_sources import _publish_bucket_sources
    from flagmega.artifacts.module import _write_launch_abi

    if backend.name != "triton" or input_ir is not None or kernel_rewrite is not None:
        raise ArtifactError("Multi-bucket refresh requires Triton and the existing bucket IR.")
    refreshed = []
    for descriptor, bucket in zip(manifest["buckets"], package.buckets, strict=True):
        module = bucket.module
        relative = bucket_path(bucket.spec.id)
        backend.validate_refresh(bucket.manifest)
        with tempfile.TemporaryDirectory(prefix=".flagmega-codegen-", dir=artifact) as staging:
            bucket_dir = Path(staging)
            codegen, extra = backend.render_artifact(CodegenRenderRequest(
                module, bucket_dir, manifest["target"], module.metadata.get("target_capability", {}), {}, dumper,
            ))
            sections = _publish_bucket_sources(artifact, bucket_dir, relative, backend, codegen, extra)
        previous = set(backend.required_sections(bucket.manifest)) | {"codegen.source", SECTION_NAME}
        launch_path = f"{relative}/program_abi-{launch_identity(codegen, module.semantic_hash)}.json"
        launch = _write_launch_abi(artifact, module, codegen, relative=launch_path)
        updated_sections = [section for section in descriptor["sections"] if section["name"] not in previous]
        updated_sections.extend(section.to_data() for section in (*sections, launch))
        facts = bucket_abi_facts(bucket.spec, module, codegen)
        if any(value != descriptor[key] for key, value in facts.items() if key != DIGEST_FIELD):
            raise ArtifactError(f"Codegen refresh would change bucket {bucket.spec.id!r} execution geometry.")
        updated = {**descriptor, **facts, "codegen": codegen, "sections": updated_sections}
        by_name = section_map(parse_sections(updated_sections, allow_shared_programs=True))
        verify_executable(artifact, {**bucket.manifest, **updated}, module, backend.name, by_name, backend)
        verify_external_shape_contract(package.abi["arguments"], bucket.spec, module, codegen)
        refreshed.append(updated)
    manifest_path = artifact / "artifact.json"
    if manifest_path.read_bytes() != before:
        raise ArtifactError("Artifact manifest changed during codegen refresh; refusing to overwrite it.")
    write_json_atomic(manifest_path, {**manifest, "buckets": refreshed})
    return artifact

def _verify_refresh_readonly(artifact, manifest, original, replacement):
    if (original.entry != replacement.entry
            or original.metadata.get("target") != replacement.metadata.get("target")
            or {output: recipe.fingerprint for recipe in original.constant_recipes for output in recipe.outputs}
            != {output: recipe.fingerprint for recipe in replacement.constant_recipes for output in recipe.outputs}):
        raise ArtifactError("Replacement IR differs in entry, target or readonly recipes.")
    for key in ("expert_bank", "host_staging_tables", "host_token_embedding", "ple_layer_ids",
                "checkpoint_path", "revision", "model_prefix"):
        if original.metadata.get(key) != replacement.metadata.get(key):
            raise ArtifactError(f"Replacement IR differs in readonly metadata {key!r}.")
    if manifest.get("host_staging") is not None:
        verify_host_staging_abi(replacement, manifest["host_staging"])
    if manifest.get("rdata") is not None:
        root = resolve_artifact_path(artifact, manifest["rdata"]["index"]).parent
        verify_rdata(root, module=replacement, verify_image_bytes=False)
