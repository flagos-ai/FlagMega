# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable FlagMega compiler artifact with a strict section/ABI manifest."""

from __future__ import annotations

import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.abi.package.launch_attestation import (
    DIGEST_FIELD,
    SECTION_KIND,
    SECTION_NAME,
    launch_facts,
    launch_identity,
)
from flagmega.abi.programs.contracts import program_source_records
from flagmega.artifacts.host_staging import (
    pack_host_staging,
    verify_host_staging_abi,
)
from flagmega.artifacts.manifest import (
    ARTIFACT_SCHEMA,
    ARTIFACT_SCHEMA_V3,
    module_abi,
    record_section,
    write_json_atomic,
)
from flagmega.artifacts.metadata.bucket_sources import _publish_bucket_sources as _publish_bucket_sources
from flagmega.artifacts.metadata.bucket_sources import _record_codegen_sections as _record_codegen_sections
from flagmega.artifacts.metadata.bucket_sources import _share_program as _share_program
from flagmega.artifacts.metadata.refresh import refresh_artifact_codegen as refresh_artifact_codegen
from flagmega.artifacts.multi_bucket import (
    MULTI_BUCKET_ABI_SCHEMA,
    MULTI_BUCKET_ABI_SECTION,
    bucket_abi_facts,
    bucket_path,
    external_dim_bounds,
    external_shape_contract,
    verify_external_shape_contract,
    verify_shared_staging_requests,
)
from flagmega.artifacts.rdata import pack_rdata
from flagmega.artifacts.reader import (
    ARTIFACT_VERSION as ARTIFACT_VERSION,
)
from flagmega.artifacts.reader import (
    ARTIFACT_VERSION_V3,
    _image_kind,
)
from flagmega.artifacts.reader import (
    load_artifact as load_artifact,
)
from flagmega.contracts.codegen import (
    CodegenBackend,
    CodegenRenderRequest,
    load_codegen_backend_registry,
)
from flagmega.errors import ArtifactError, IRVerificationError
from flagmega.ir import (
    IRModule,
    companion_suffix,
    emit_module,
    verify_buffer_plan,
    verify_module,
)
from flagmega.ir.core.model import _to_data
from flagmega.ir.schemas.pinned_readonly import extract_pinned_readonly_plan
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2
from flagmega.weight_quantization import uses_int8_weights

if TYPE_CHECKING:
    from flagmega.diagnostics import Dumper
    from flagmega.io.checkpoint_storage import CheckpointStorage

def _registered_codegen_backend(name: str, backend: CodegenBackend | None = None) -> CodegenBackend:
    if backend is not None:
        if backend.name != name:
            raise ArtifactError(f"Codegen backend {backend.name!r} does not match artifact backend {name!r}.")
        return backend
    try:
        return load_codegen_backend_registry().get(name)
    except ValueError as error:
        raise ArtifactError(str(error)) from error

def write_artifact(
    module: IRModule,
    output_dir: str | Path,
    *,
    target: str,
    checkpoint: CheckpointStorage | None = None,
    emit_executable: bool = False,
    emit_source: bool = False,
    codegen_backend: str = "triton",
    backend: CodegenBackend | None = None,
    backend_options: Mapping[str, object] | None = None,
    cpp_max_registers: int | None = None,
    cpp_operator_profile: str | None = None,
    cpp_build_library: bool = True,
    triton_trace=None,
    readonly_layout_policy=None,
    dumper: Dumper | None = None,
    rdata_cache_dir: str | Path | None = None,
    readonly_source=None,
    require_reflink: bool = False,
    expert_bank_manifest: str | Path | None = None,
    expert_bank_grid: str | Path | None = None,
    expert_bank_pins: Mapping[str, object] | None = None,
) -> Path:
    """Write an artifact, optionally requiring payload clones to share extents.

    The explicit policy crosses the asset worker boundary. It does not prohibit
    ordinary checkpoint materialization or copying small metadata files.

    ``cpp_build_library=False`` writes a Hexagon C++ intermediate for a caller
    that links several programs into one library. The linked library is
    required to run the programs.
    """
    if not cpp_build_library and (codegen_backend != "cpp" or not emit_executable):
        raise ArtifactError("cpp_build_library=False requires an executable C++ artifact.")
    if type(require_reflink) is not bool:
        raise TypeError("require_reflink must be a bool")
    backend = _registered_codegen_backend(codegen_backend, backend)
    options = dict(backend_options or {})
    options.update({key: value for key, value in (
        ("cpp_max_registers", cpp_max_registers),
        ("cpp_operator_profile", cpp_operator_profile),
        ("cpp_build_library", None if cpp_build_library else False),
        ("triton_trace", triton_trace),
        ("readonly_layout_policy", readonly_layout_policy),
    ) if value is not None})
    backend.validate_options(options, target=target, emit_executable=emit_executable)
    verify_module(module)
    plan = None
    if module.stage == "bufferized_tir":
        from flagmega.ir import verify_buffer_plan

        plan = verify_buffer_plan(module)
    if emit_source and (
        emit_executable or checkpoint is not None or backend.name != "triton" or module.stage != "bufferized_tir"
    ):
        raise ArtifactError("Source-only emission requires bufferized Triton IR and no executable or checkpoint.")
    if uses_int8_weights(module) and codegen_backend != "cpp":
        raise ArtifactError(
            "int8 weights are only implemented by the C++ backend; "
            f"codegen_backend is {codegen_backend!r}."
        )
    if checkpoint is not None and plan is None:
        raise ArtifactError("Readonly data can only be packed from bufferized_tir.")
    if emit_executable and plan is not None and plan.rdata_bytes and checkpoint is None:
        raise ArtifactError(
            "Executable artifacts with readonly-data buffers require a checkpoint to materialize rdata; "
            "pass --checkpoint when compiling or resuming edited Python IR.")
    if (emit_executable and checkpoint is None and
            (module.metadata.get("host_staging_tables") is not None)):
        raise ArtifactError("Executable artifacts with host staging require a checkpoint to snapshot lookup tables.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=expert_bank_pins is None)
    bank = None if plan is None else plan.expert_bank
    bank_descriptor, bank_sections = _pack_expert_assets(
        module, bank, checkpoint, destination, emit_executable, target, backend,
        expert_bank_manifest, expert_bank_grid, expert_bank_pins, require_reflink,
    )
    host_staging, host_staging_sections = (
        pack_host_staging(module, checkpoint, destination, require_reflink=require_reflink)
        if emit_executable and checkpoint is not None else (None, [])
    )
    ir_dir = destination / "ir"
    ir_dir.mkdir(exist_ok=True)
    # IR and source emission read immutable compiler objects; packing writes
    # disjoint asset files and spends its time in NumPy, hashing and I/O. Start
    # both producers together rather than putting serialization on the weight
    # materialization critical path. Publish the manifest only after both join.
    source_layout = getattr(backend, "supports_source_layout", lambda target: True)(target)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="flagmega-assets") as worker:
        rdata_future = (
            worker.submit(pack_rdata, module, checkpoint, destination / "assets",
                          cache_dir=rdata_cache_dir, readonly_source=readonly_source,
                          require_reflink=require_reflink, source_layout=source_layout)
            if checkpoint is not None else None
        )
        final_ir = emit_module(module, ir_dir / "final.py")
        rendered, extra_sections = (
            backend.render_artifact(CodegenRenderRequest(
                module, destination, target, module.metadata.get("target_capability", {}), options, dumper,
            )) if emit_executable or emit_source else (None, ())
        )
        rdata = rdata_future.result() if rdata_future is not None else None
    if plan is not None and not emit_executable:
        backend.dump_schedules(module, dumper)
    sections = [
        record_section(destination, final_ir, name="ir.python", kind="ir.python/v1"),
        record_section(
            destination,
            final_ir.with_suffix(companion_suffix(module)),
            name="ir.text",
            kind="ir.text/v1",
        ),
    ]
    if rdata is not None:
        sections.extend(_readonly_sections(destination, rdata))
    codegen = rendered if emit_executable else None
    abi_section = None
    if codegen is not None:
        abi_section = _write_package_abi(destination, module, backend)
        if abi_section is not None:
            sections.append(abi_section)
    if rendered is not None:
        sections.extend(_record_codegen_sections(destination, backend, rendered, extra_sections))
    if codegen is not None:
        launch_section = _write_launch_abi(destination, module, codegen)
        if launch_section is not None:
            sections.append(launch_section)
    manifest = {
        "flagmega_artifact_version": ARTIFACT_VERSION,
        "schema": ARTIFACT_SCHEMA,
        "status": "executable" if codegen is not None else "compiler_ir",
        "target": target,
        "entry": module.entry,
        "dialect": module.dialect,
        "stage": module.stage,
        "semantic_hash": module.semantic_hash,
        "abi": module_abi(module),
        "sections": [section.to_data() for section in (*sections, *bank_sections, *host_staging_sections)],
        "final_ir": final_ir.relative_to(destination).as_posix(),
        "final_text": final_ir.with_suffix(companion_suffix(module)).relative_to(destination).as_posix(),
        "selections": [record.to_data() for record in module.selections],
        "metadata": _to_data(module.metadata),
        "rdata": None if rdata is None else {
            "index": "assets/rdata.index.json",
            "image": None if rdata["image"] is None else "assets/rdata.bin",
            "nbytes": rdata["nbytes"],
            "sha256": rdata["sha256"],
            "digest_kind": rdata.get("digest_kind", "sha256"),
        },
        **({"host_staging": host_staging} if host_staging is not None else {}),
        **({"expert_bank": bank_descriptor} if bank_descriptor is not None else {}),
        "codegen": codegen,
        **({"package_abi": "abi.package"} if abi_section is not None else {}),
        # Stated even for a compiler_ir artifact: "which backend would emit
        # this" is a property of the compile, and the loader needs it before
        # it has looked at the codegen descriptor.
        "codegen_backend": codegen_backend,
    }
    write_json_atomic(destination / "artifact.json", manifest)
    return destination

def _readonly_sections(destination, rdata):
    yield record_section(destination, destination / "assets" / "rdata.index.json",
                         name="rdata.index", kind="rdata.index/v1")
    if rdata["image"] is None:
        return
    yield record_section(
        destination, destination / "assets" / "rdata.bin", name="rdata.image",
        kind=_image_kind(rdata.get("digest_kind")), known_sha256=rdata["sha256"], known_nbytes=rdata["nbytes"],
    )
    for index, source in enumerate(rdata.get("sources", [])):
        if "external" in source:
            continue  # referenced in place, not part of the artifact (verified against the index at load)
        yield record_section(
            destination, destination / "assets" / source["path"], name=f"rdata.source.{index}", kind="rdata.source/v1",
            known_sha256=source["sha256"], known_nbytes=source["nbytes"],
        )

def write_multi_bucket_artifact(
    result, output_dir: str | Path, *, target: str,
    checkpoint: CheckpointStorage | None = None, codegen_backend: str = "triton",
    backend: CodegenBackend | None = None, backend_options: Mapping[str, object] | None = None,
    rdata_cache_dir: str | Path | None = None,
) -> Path:
    """Emit executable bucket packages over one verified readonly byte layout."""
    backend = _registered_codegen_backend(codegen_backend, backend)
    if backend.name not in {"triton", "cpp"}:
        raise ArtifactError("Multi-bucket artifacts require Triton or C++ call-graph codegen.")
    options = dict(backend_options or {})
    backend.validate_options(options, target=target, emit_executable=True)
    anchor = result.anchor
    if any(bucket.module.stage != "bufferized_tir" for bucket in result.buckets):
        raise ArtifactError("Executable multi-bucket emission requires bufferized_tir for every bucket.")
    try:
        pinned = extract_pinned_readonly_plan(anchor.module)
        for bucket in result.buckets:
            verify_shared_staging_requests(anchor.module, bucket.module)
            pinned.verify_matches(extract_pinned_readonly_plan(bucket.module), stage=bucket.module.stage)
    except IRVerificationError as error:
        raise ArtifactError(str(error)) from error
    if pinned.segment_nbytes and checkpoint is None:
        raise ArtifactError("Multi-bucket readonly weights require a checkpoint.")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    def write_bucket(bucket):
        return _write_bucket_package(destination, bucket, backend, target, options)

    if len(result.buckets) > 1 and os.getenv("FLAGMEGA_PARALLEL_BUCKET_BUILD") == "1":
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="flagmega-bucket") as workers:
            descriptors = list(workers.map(write_bucket, result.buckets))
    else:
        descriptors = [write_bucket(bucket) for bucket in result.buckets]
    anchor_descriptor = next(item for item in descriptors if item["id"] == anchor.spec.id)
    declaration = result.declaration
    declared = declaration is not None and declaration["schema"] == DECLARATION_SCHEMA_V2 and declaration["enable"]
    source = result.source_module if declared else anchor.module
    if not declared:
        # Publish the unbucketed executable as a single interval contract.
        declaration = {
            "schema": DECLARATION_SCHEMA_V2, "enable": False,
            "buckets": [{"id": anchor.spec.id, "ranges": anchor_descriptor["ranges"]}],
        }
    contract_module, contract_codegen = anchor.module, anchor_descriptor["codegen"]
    if anchor.module.metadata.get("prefill_taps_only") is True:
        decode, = (bucket for bucket in result.buckets if bucket.spec.ranges.get("tokens", (0, 0))[0] == 1)
        decode_descriptor, = (item for item in descriptors if item["id"] == decode.spec.id)
        contract_module, contract_codegen = decode.module, decode_descriptor["codegen"]
    contract = external_shape_contract(source, contract_module, contract_codegen)
    for bucket, descriptor in zip(result.buckets, descriptors, strict=True):
        verify_external_shape_contract(contract, bucket.spec, bucket.module, descriptor["codegen"])

    shared = {"segment_nbytes": pinned.segment_nbytes}
    sections = []
    if checkpoint is not None:
        index = pack_rdata(anchor.module, checkpoint, destination / "assets", cache_dir=rdata_cache_dir)
        sections.extend(_readonly_sections(destination, index))
        shared.update({
            "index": "assets/rdata.index.json", "image": None if index["image"] is None else "assets/rdata.bin",
            "nbytes": index["nbytes"],
            "sha256": index["sha256"], "digest_kind": index.get("digest_kind", "sha256"),
        })
    bank = verify_buffer_plan(anchor.module).expert_bank
    bank_descriptor, bank_sections = _pack_expert_assets(
        anchor.module, bank, checkpoint, destination, True, target, backend, None, None, None, False,
    )
    host_staging = None
    if anchor.module.metadata.get("host_staging_tables") is not None:
        if checkpoint is None:
            raise ArtifactError("Host staging requires a checkpoint to snapshot lookup tables.")
        host_staging, host_sections = pack_host_staging(anchor.module, checkpoint, destination)
        sections.extend(host_sections)
        for bucket in result.buckets:
            verify_host_staging_abi(bucket.module, host_staging)
    sections.extend(bank_sections)
    max_workspace = max(descriptor["workspace_nbytes"] for descriptor in descriptors)
    abi_path = destination / "multi_bucket_abi.json"
    write_json_atomic(abi_path, {
        "schema": MULTI_BUCKET_ABI_SCHEMA,
        "entry": anchor.module.entry,
        "arguments": contract,
        "dim_bounds": external_dim_bounds(contract),
        "max_workspace_nbytes": max_workspace,
        "rdata_segment_nbytes": pinned.segment_nbytes,
    })
    sections.append(record_section(destination, abi_path, name=MULTI_BUCKET_ABI_SECTION,
                                   kind=MULTI_BUCKET_ABI_SCHEMA))
    write_json_atomic(destination / "artifact.json", {
        "flagmega_artifact_version": ARTIFACT_VERSION_V3,
        "schema": ARTIFACT_SCHEMA_V3,
        "status": "executable",
        "target": target,
        "codegen_backend": backend.name,
        "default_entry": anchor.module.entry,
        "anchor_bucket_id": anchor.spec.id,
        "shape_bucket": _to_data(declaration),
        "shared_readonly": shared,
        **({"host_staging": host_staging} if host_staging is not None else {}),
        **({"expert_bank": bank_descriptor} if bank_descriptor is not None else {}),
        "max_workspace_nbytes": max_workspace,
        "buckets": descriptors,
        "sections": [section.to_data() for section in sections],
        "multi_bucket_abi": MULTI_BUCKET_ABI_SECTION,
    })
    return destination

def _write_bucket_package(destination, bucket, backend, target, options):
    module = bucket.module
    relative = bucket_path(bucket.spec.id)
    bucket_dir = destination / relative
    ir_dir = bucket_dir / "ir"
    ir_dir.mkdir(parents=True, exist_ok=True)
    final_ir = emit_module(module, ir_dir / "final.py")
    final_text = final_ir.with_suffix(companion_suffix(module))
    codegen, extra = backend.render_artifact(CodegenRenderRequest(
        module, bucket_dir, target, module.metadata.get("target_capability", {}), options, None,
    ))
    facts = bucket_abi_facts(bucket.spec, module, codegen)
    sections = [
        record_section(destination, final_ir, name="ir.python", kind="ir.python/v1"),
        record_section(destination, final_text, name="ir.text", kind="ir.text/v1"),
        _write_package_abi(destination, module, backend, relative=f"{relative}/package_abi.json"),
    ]
    sections.extend(_publish_bucket_sources(destination, bucket_dir, relative, backend, codegen, extra))
    sections.append(_write_launch_abi(destination, module, codegen, relative=f"{relative}/program_abi.json"))
    facts[DIGEST_FIELD] = codegen[DIGEST_FIELD]
    return {
        **facts, "entry": module.entry, "stage": module.stage, "dialect": module.dialect,
        "semantic_hash": module.semantic_hash, "abi": module_abi(module), "package_abi": "abi.package",
        "codegen": codegen, "metadata": _to_data(module.metadata),
        "ir_path": final_ir.relative_to(destination).as_posix(),
        "final_text": final_text.relative_to(destination).as_posix(),
        "sections": [section.to_data() for section in sections],
    }


def _pack_expert_assets(
    module, bank, checkpoint, destination, emit_executable, target, backend,
    expert_bank_manifest, expert_bank_grid, expert_bank_pins, require_reflink,
):
    bank_descriptor, bank_sections = None, []
    if bank is not None and emit_executable:
        if not backend.supports_expert_bank(target):
            raise ArtifactError("Expert bank execution requires the SM120 Triton runtime.")
        if bank.nvfp4 is not None:
            if checkpoint is None or any(value is not None for value in
                                         (expert_bank_manifest, expert_bank_grid, expert_bank_pins)):
                raise ArtifactError("ModelOpt expert bank requires its safetensors checkpoint.")
            from flagmega.artifacts.source_layout import pack_modelopt_expert_bank

            bank_descriptor, bank_sections = pack_modelopt_expert_bank(
                destination, bank, checkpoint, module.metadata["model_prefix"])
        else:
            from flagmega.artifacts.source_layout import snapshot_expert_bank

            bank_descriptor, bank_sections = snapshot_expert_bank(
                destination, bank, expert_bank_manifest, expert_bank_grid, require_reflink=require_reflink,
                pins=expert_bank_pins)
    elif expert_bank_manifest is not None or expert_bank_grid is not None or expert_bank_pins is not None:
        raise ArtifactError("Expert bank assets require an executable with a typed expert bank plan.")
    return bank_descriptor, bank_sections

def _write_package_abi(destination, module, backend, *, relative="package_abi.json"):
    describe = getattr(backend, "describe_package_abi", None)
    descriptor = None if describe is None else describe(module)
    if descriptor is None:
        return None
    path = destination / relative
    write_json_atomic(path, descriptor)
    return record_section(destination, path, name="abi.package", kind="abi.package/v1")

def _write_launch_abi(destination, module, codegen, *, relative="program_abi.json"):
    if DIGEST_FIELD not in codegen:
        return None
    codegen[DIGEST_FIELD] = launch_identity(codegen, module.semantic_hash)
    path = destination / relative
    facts = launch_facts(codegen, module.semantic_hash)
    if codegen.get("q8_schedule") is not None:
        facts["q8_sources"] = {
            record["symbol"]: record["source_sha256"] for record in program_source_records(codegen)
        }
    write_json_atomic(path, facts)
    return record_section(destination, path, name=SECTION_NAME, kind=SECTION_KIND)
