# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read and verify packaged IR, source and storage without bootstrapping a compiler."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from flagmega.abi.package.launch_attestation import (
    SECTION_NAME,
    VerifiedExecutionPackage,
)
from flagmega.artifacts.host_staging import (
    HOST_STAGING_SOURCE_KIND,
    verify_host_staging,
    verify_host_staging_abi,
)
from flagmega.artifacts.manifest import (
    ARTIFACT_SCHEMA,
    ARTIFACT_SCHEMA_V3,
    parse_sections,
    require_sections,
    resolve_artifact_path,
    section_map,
    verify_sections,
)
from flagmega.artifacts.metadata.reader_contracts import _image_kind as _image_kind
from flagmega.artifacts.metadata.reader_contracts import verify_executable as verify_executable
from flagmega.artifacts.multi_bucket import (
    MULTI_BUCKET_ABI_SCHEMA,
    MULTI_BUCKET_ABI_SECTION,
    bucket_abi_facts,
    bucket_path,
    external_dim_bounds,
    verify_external_shape_contract,
    verify_shared_staging_requests,
)
from flagmega.artifacts.source_layout import strict_json_loads, verify_expert_bank_assets
from flagmega.contracts.codegen import CodegenBackend
from flagmega.errors import ArtifactError, CodegenError, IRSchemaError, IRVerificationError
from flagmega.ir import IRModule, text_source, verify_buffer_plan
from flagmega.ir.schemas.pinned_readonly import extract_pinned_readonly_plan
from flagmega.ir.schemas.shape_bucket import (
    BINDING_KEY,
    DECLARATION_SCHEMA_V2,
    REFINEMENT_SCHEMA,
    ShapeBucketSpec,
    parse_shape_bucket,
    shape_bucket_declaration,
    shape_bucket_specs,
)
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import launch_chip_count

ARTIFACT_VERSION = 2

ARTIFACT_VERSION_V3 = 3

PACKAGE_ABI_SECTION = "abi.package"

_BUILTIN_SOURCE_KINDS = {"triton": "codegen.triton-python/v1", "cpp": "codegen.cpp-source/v1"}

def load_artifact(
    path: str | Path, *, verify_rdata_payload: bool = True,
    backend: CodegenBackend | None = None, expert_bank_pins: Mapping[str, object] | None = None,
) -> tuple[dict[str, object], IRModule]:
    """Read verified artifact metadata and its trusted Python IR checkpoint."""
    manifest, module, _ = _read_artifact(
        path, verify_rdata_payload=verify_rdata_payload, backend=backend, expert_bank_pins=expert_bank_pins,
    )
    return manifest, module

def read_artifact_manifest(artifact: Path) -> dict[str, object]:
    manifest_path = artifact / "artifact.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"FlagMega artifact manifest is missing: {manifest_path}.")
    try:
        manifest = strict_json_loads(manifest_path.read_bytes())
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Cannot read FlagMega artifact manifest {manifest_path}: {error}.") from error
    if not isinstance(manifest, dict):
        raise ArtifactError("FlagMega artifact manifest must be a JSON object.")
    return manifest

def _read_artifact(
    path: str | Path,
    *,
    verify_rdata_payload: bool = True,
    backend: CodegenBackend | None = None,
    expert_bank_pins: Mapping[str, object] | None = None,
    trust_verified: bool = False,
):
    """Load and verify an artifact's manifest, sections and IR.

    ``verify_rdata_payload=False`` defers rdata, expert image, and host staging
    payload digests to the runtime. Expert tables and every metadata and
    contract check still run. Leave it enabled for artifact audits.

    ``trust_verified=True`` is an explicit opt-in for an already-verified local
    artifact: manifest schemas, section paths, file existence, and exact byte
    sizes are still checked, while redundant full-file SHA-256 hashing, compact
    script regeneration, and Triton source re-rendering are skipped.
    """

    from flagmega.artifacts.metadata.reader_contracts import (
        _load_ir,
        _supports_expert_bank,
        _verify_artifact_section_contract,
        _verify_manifest_module_contract,
        _verify_readonly_artifact_sections,
    )

    artifact = Path(path).resolve()
    manifest = read_artifact_manifest(artifact)
    from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact

    if manifest.get("schema") == SERVE_ARTIFACT_SCHEMA:
        if expert_bank_pins is not None:
            raise ArtifactError("Minimal serve artifacts do not accept expert bank pins.")
        return verify_serve_artifact(
            artifact,
            verify_payloads=verify_rdata_payload,
            trust_verified=trust_verified,
        )
    if manifest.get("schema") == ARTIFACT_SCHEMA_V3:
        if expert_bank_pins is not None:
            raise ArtifactError("Multi-bucket artifacts do not accept expert bank pins.")
        package = _read_multi_bucket(
            artifact, manifest, verify_rdata_payload=verify_rdata_payload,
            backend=backend, trust_verified=trust_verified,
        )
        anchor = next(bucket for bucket in package.buckets if bucket.spec.id == manifest["anchor_bucket_id"])
        return manifest, anchor.module, package
    version = manifest.get("flagmega_artifact_version")
    if version != ARTIFACT_VERSION or manifest.get("schema") != ARTIFACT_SCHEMA:
        raise ArtifactError(
            f"Unsupported FlagMega artifact version/schema {version!r}/{manifest.get('schema')!r}.")
    sections = parse_sections(manifest.get("sections"))
    rdata_descriptor = manifest.get("rdata")
    deferred_hashes = (
        frozenset({"rdata.image", *(section.name for section in sections if section.kind == "rdata.source/v1")})
        if rdata_descriptor is not None
        else frozenset()
    )
    bank_section_names = {section.name for section in sections if section.name.startswith("expert_bank.")}
    host_section_names = {section.name for section in sections if section.kind == HOST_STAGING_SOURCE_KIND}
    verify_sections(
        artifact, sections,
        defer_hashes=(
            frozenset(section.name for section in sections)
            if trust_verified
            else deferred_hashes | bank_section_names | host_section_names
        ),
    )
    by_name = section_map(sections)
    host_staging = manifest.get("host_staging")
    if "host_staging" in manifest and (host_staging is None or manifest.get("status") != "executable"):
        raise ArtifactError("Host staging requires a descriptor on an executable artifact.")
    verify_host_staging(
        artifact, host_staging, by_name, verify_payload=verify_rdata_payload and not trust_verified,
    )
    status, codegen_backend = _verify_artifact_section_contract(rdata_descriptor, manifest, backend, by_name)
    module = _load_ir(resolve_artifact_path(artifact, by_name["ir.python"].path), verify=not trust_verified)
    _verify_manifest_module_contract(manifest, module, trust_verified=trust_verified)
    package = None
    if status == "executable":
        package = verify_executable(
            artifact, manifest, module, codegen_backend, by_name, backend, trust_verified=trust_verified,
        )
    elif manifest.get("codegen") is not None or {"abi.package", SECTION_NAME} & by_name.keys():
        raise ArtifactError("compiler_ir artifact cannot contain executable codegen or ABI sections.")
    if (status == "executable" and host_staging is None
            and module.metadata.get("host_staging_tables") is not None):
        raise ArtifactError("Host-staged decode requires a host staging descriptor.")
    if host_staging is not None:
        verify_host_staging_abi(module, host_staging)
    bank_descriptor = manifest.get("expert_bank")
    bank_request = module.metadata.get("expert_bank")
    if bank_request is not None and manifest["status"] == "executable":
        if module.stage != "bufferized_tir" or not _supports_expert_bank(codegen_backend, manifest["target"], backend):
            raise ArtifactError("Expert bank execution requires bufferized SM120 Triton.")
        bank = verify_buffer_plan(module).expert_bank
        verify_expert_bank_assets(
            artifact, bank_descriptor, bank, by_name,
            verify_images=verify_rdata_payload and not trust_verified, pins=expert_bank_pins,
        )
    elif bank_descriptor is not None or bank_section_names or expert_bank_pins is not None:
        raise ArtifactError("Artifact has expert bank assets without an executable expert bank binding.")
    final_text = resolve_artifact_path(artifact, by_name["ir.text"].path)
    if not trust_verified and final_text.read_text(encoding="utf-8") != text_source(module):
        raise ArtifactError("FlagMega artifact compact IL/script dump is stale.")
    _verify_readonly_artifact_sections(
        rdata_descriptor, by_name, artifact, module, verify_rdata_payload and not trust_verified,
    )
    return manifest, module, package

@dataclass(frozen=True)
class VerifiedBucket:
    spec: ShapeBucketSpec
    manifest: dict
    module: IRModule
    package: VerifiedExecutionPackage

@dataclass(frozen=True)
class VerifiedMultiBucketPackage:
    abi: dict
    buckets: tuple[VerifiedBucket, ...]

@dataclass(frozen=True)
class VerifiedCppProgram:
    id: str
    tokens: int
    manifest: dict
    module: object

@dataclass(frozen=True)
class VerifiedCppProgramBundle:
    decode_id: str
    programs: tuple[VerifiedCppProgram, ...]

def verify_artifact(path, *, backend=None):
    """Verify all sections and executable contracts of a v2 or v3 artifact."""
    return load_artifact(path, backend=backend)

def verify_multi_bucket_artifact(path, *, backend=None):
    artifact = Path(path).resolve()
    manifest = read_artifact_manifest(artifact)
    return _read_multi_bucket(artifact, manifest, verify_rdata_payload=True, backend=backend)

def _read_multi_bucket(artifact, manifest, *, verify_rdata_payload, backend, trust_verified=False):
    try:
        return _verify_multi_bucket(
            artifact, manifest, verify_rdata_payload, backend, trust_verified=trust_verified,
        )
    except (OSError, KeyError, TypeError, ValueError, CodegenError, IRSchemaError, IRVerificationError) as error:
        raise ArtifactError(f"Invalid multi-bucket artifact: {error}") from error

def _verify_multi_bucket(artifact, manifest, verify_rdata_payload, backend, *, trust_verified=False):
    from flagmega.artifacts.metadata.reader_contracts import _verify_readonly_artifact_sections

    if (manifest.get("schema") != ARTIFACT_SCHEMA_V3
            or manifest.get("flagmega_artifact_version") != ARTIFACT_VERSION_V3
            or manifest.get("status") != "executable"):
        raise ArtifactError("Expected an executable flagmega.artifact/v3 manifest.")
    declaration = parse_shape_bucket(manifest["shape_bucket"])
    if declaration["schema"] != DECLARATION_SCHEMA_V2:
        raise ArtifactError("Multi-bucket artifact requires a shape-bucket/v2 declaration.")
    specs = {spec.id: spec for spec in shape_bucket_specs(declaration)}
    if not declaration["enable"] and len(specs) != 1:
        raise ArtifactError("An unbucketed artifact requires one executable bucket.")

    sections = parse_sections(manifest["sections"])
    deferred = frozenset(section.name for section in sections
                         if section.name == "rdata.image" or section.kind == "rdata.source/v1")
    bank_sections = {section.name for section in sections if section.name.startswith("expert_bank.")}
    host_sections = {section.name for section in sections if section.kind == HOST_STAGING_SOURCE_KIND}
    verify_sections(
        artifact, sections,
        defer_hashes=(
            frozenset(section.name for section in sections)
            if trust_verified
            else deferred | bank_sections | host_sections
        ),
    )
    by_name = section_map(sections)
    require_sections(by_name, {MULTI_BUCKET_ABI_SECTION: MULTI_BUCKET_ABI_SCHEMA})
    abi_section = by_name[MULTI_BUCKET_ABI_SECTION]
    if manifest["multi_bucket_abi"] != abi_section.name or abi_section.path != "multi_bucket_abi.json":
        raise ArtifactError("Multi-bucket artifact has an invalid ABI section reference.")
    abi = strict_json_loads(resolve_artifact_path(artifact, abi_section.path).read_bytes())
    descriptors = manifest["buckets"]
    if not isinstance(descriptors, list) or not descriptors:
        raise ArtifactError("Multi-bucket artifact must contain at least one bucket.")
    ids = [item["id"] for item in descriptors]
    if ids != [identity for identity in specs if identity in ids]:
        raise ArtifactError("Multi-bucket descriptors must be unique and in declaration order.")
    buckets = tuple(
        _verify_bucket(
            artifact, manifest, declaration, specs[item["id"]], item, abi, backend,
            trust_verified=trust_verified,
        )
        for item in descriptors
    )
    anchor = next((bucket for bucket in buckets if bucket.spec.id == manifest["anchor_bucket_id"]), None)
    if anchor is None:
        raise ArtifactError("Multi-bucket artifact does not identify a compiled anchor bucket.")
    pinned = extract_pinned_readonly_plan(anchor.module)
    for bucket in buckets:
        verify_shared_staging_requests(anchor.module, bucket.module)
        pinned.verify_matches(extract_pinned_readonly_plan(bucket.module), stage=bucket.module.stage)
    shared = manifest["shared_readonly"]
    if type(shared["segment_nbytes"]) is not int or shared["segment_nbytes"] != pinned.segment_nbytes:
        raise ArtifactError("Shared readonly segment differs from the anchor layout.")
    if shared.get("image") is not None:
        require_sections(by_name, {"rdata.index": "rdata.index/v1",
                                   "rdata.image": _image_kind(shared.get("digest_kind"))})
        if shared.get("index") != "assets/rdata.index.json" or shared["image"] != "assets/rdata.bin":
            raise ArtifactError("Multi-bucket artifact requires one top-level rdata index and image.")
        index = _verify_readonly_artifact_sections(
            shared, by_name, artifact, anchor.module, verify_rdata_payload and not trust_verified,
        )
        if index["image"] != "rdata.bin":
            raise ArtifactError("Shared readonly index must identify the top-level rdata image.")
        compact = any(owner.storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP
                      for owner in pinned.owners)
        if compact and any(launch_chip_count(bucket.module) != index["chip_count"] for bucket in buckets):
            raise ArtifactError("Bucket chip count differs from the shared readonly image.")
    elif pinned.segment_nbytes or deferred or "rdata.index" in by_name:
        raise ArtifactError("Multi-bucket artifact is missing its shared readonly image.")

    _verify_shared_staging(
        artifact, manifest, anchor, buckets, by_name, bank_sections,
        verify_rdata_payload and not trust_verified, backend,
    )

    max_workspace = max(item["workspace_nbytes"] for item in descriptors)
    if manifest["max_workspace_nbytes"] != max_workspace or abi != {
        "schema": MULTI_BUCKET_ABI_SCHEMA,
        "entry": manifest["default_entry"],
        "arguments": abi["arguments"],
        "dim_bounds": external_dim_bounds(abi["arguments"]),
        "max_workspace_nbytes": max_workspace,
        "rdata_segment_nbytes": pinned.segment_nbytes,
    }:
        raise ArtifactError("Multi-bucket ABI does not match its external dimensions or memory envelope.")
    return VerifiedMultiBucketPackage(abi, buckets)

def _verify_shared_staging(artifact, manifest, anchor, buckets, by_name, bank_sections, verify_rdata_payload, backend):
    from flagmega.artifacts.metadata.reader_contracts import _supports_expert_bank

    host_staging = manifest.get("host_staging")
    if (anchor.module.metadata.get("host_staging_tables") is None) != ("host_staging" not in manifest):
        raise ArtifactError("Shared host staging descriptor differs from the bucket IR requests.")
    if "host_staging" in manifest and host_staging is None:
        raise ArtifactError("Shared host staging descriptor is missing.")
    verify_host_staging(artifact, host_staging, by_name, verify_payload=verify_rdata_payload)
    if host_staging is not None:
        for bucket in buckets:
            verify_host_staging_abi(bucket.module, host_staging)
    bank = verify_buffer_plan(anchor.module).expert_bank
    if bank is not None:
        if not _supports_expert_bank(manifest["codegen_backend"], manifest["target"], backend):
            raise ArtifactError("Shared expert bank requires SM120 Triton.")
        verify_expert_bank_assets(artifact, manifest["expert_bank"], bank, by_name,
                                  verify_images=verify_rdata_payload)
    elif "expert_bank" in manifest or bank_sections:
        raise ArtifactError("Shared expert bank has no bucket binding.")

def _verify_bucket(artifact, parent, declaration, spec, descriptor, abi, backend, *, trust_verified=False):
    from flagmega.artifacts.metadata.reader_contracts import (
        _load_ir,
        _verify_artifact_section_contract,
        _verify_manifest_module_contract,
    )

    prefix = bucket_path(spec.id) + "/"
    sections = parse_sections(descriptor["sections"], allow_shared_programs=True)
    for section in sections:
        if section.name.startswith(("rdata.", "expert_bank.", "host_staging.")):
            raise ArtifactError(f"Bucket {spec.id!r} must use only the shared readonly sections.")
        source = section.name == "codegen.source" or section.kind == "codegen.triton-program/v1"
        if source:
            path = Path(section.path)
            if path.parent.as_posix() != "programs" or path.stem != section.sha256:
                raise ArtifactError(f"Bucket {spec.id!r} has an invalid content-addressed program path.")
        elif not section.path.startswith(prefix):
            raise ArtifactError(f"Bucket {spec.id!r} section is outside its package directory.")
    verify_sections(
        artifact, sections,
        defer_hashes=frozenset(section.name for section in sections) if trust_verified else frozenset(),
    )
    by_name = section_map(sections)
    manifest = {**descriptor, "final_ir": descriptor["ir_path"], "target": parent["target"],
                "status": "executable", "codegen_backend": parent["codegen_backend"]}
    _, backend_name = _verify_artifact_section_contract(None, manifest, backend, by_name)
    if backend_name not in _BUILTIN_SOURCE_KINDS:
        raise ArtifactError("Multi-bucket artifact requires a Triton or C++ call graph.")
    module = _load_ir(resolve_artifact_path(artifact, descriptor["ir_path"]), verify=not trust_verified)
    _verify_manifest_module_contract(manifest, module, trust_verified=trust_verified)
    if module.metadata.get("target") != parent["target"]:
        raise ArtifactError(f"Bucket {spec.id!r} was compiled for a different target.")
    final_text = resolve_artifact_path(artifact, descriptor["final_text"])
    if (module.stage != "bufferized_tir" or module.entry != parent["default_entry"]
            or (not trust_verified and final_text.read_text(encoding="utf-8") != text_source(module))):
        raise ArtifactError(f"Bucket {spec.id!r} has a stale IR companion or invalid stage or entry.")
    if declaration["enable"]:
        actual = shape_bucket_declaration(module)
        if (actual is None or {k: v for k, v in actual.items() if k != "bucket"}
                != {k: v for k, v in declaration.items() if k != "bucket"}
                or module.metadata.get(BINDING_KEY, {}).get("schema") != REFINEMENT_SCHEMA):
            raise ArtifactError(f"Bucket {spec.id!r} final IR does not refine the shared shape declaration.")
    package = verify_executable(
        artifact, manifest, module, backend_name, by_name, backend, trust_verified=trust_verified,
    )
    if not trust_verified:
        facts = bucket_abi_facts(spec, module, manifest["codegen"])
        if any(descriptor.get(key) != value for key, value in facts.items()):
            raise ArtifactError(f"Bucket {spec.id!r} descriptor disagrees with its ranges, launch ABI or workspace.")
        verify_external_shape_contract(abi["arguments"], spec, module, manifest["codegen"])
    return VerifiedBucket(spec, manifest, module, package)
