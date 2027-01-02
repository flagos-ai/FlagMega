# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify launch, backend, and storage contracts of executable artifacts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

from flagmega.abi.formats.q8_0.schedule import verify_q8_schedule
from flagmega.abi.memory.readonly_layout import validate_layout_section
from flagmega.abi.native.program_validation import verify_native_programs
from flagmega.abi.package.launch_attestation import (
    DIGEST_FIELD,
    SECTION_KIND,
    SECTION_NAME,
    VerifiedExecutionPackage,
    launch_facts,
    verify_launch_identity,
)
from flagmega.abi.package.package_descriptor import ExecutionPackageDescriptor, describe_execution_package
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.provider import verify_native_build
from flagmega.abi.package.readonly_contract import RDATA_COMPOSITE_DIGEST_KINDS, SOURCE_LAYOUT_DIGEST
from flagmega.abi.programs.contracts import verify_program_source_sections
from flagmega.abi.programs.validation import verify_launch_resources, verify_triton_programs
from flagmega.artifacts.core.json_utils import strict_json_loads
from flagmega.artifacts.core.manifest import module_abi, require_sections, resolve_artifact_path
from flagmega.artifacts.package.triton_source import verify_triton_source
from flagmega.artifacts.readonly.reader import verify_rdata
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError
from flagmega.ir import IRModule, load_module

ARTIFACT_VERSION = 2
ARTIFACT_VERSION_V3 = 3
PACKAGE_ABI_SECTION = "abi.package"
_BUILTIN_SOURCE_KINDS = {"triton": "codegen.triton-python/v1", "cpp": "codegen.cpp-source/v1"}


def _supports_expert_bank(backend_name, target, backend):
    if backend is not None:
        return backend.supports_expert_bank(target)
    return backend_name == "triton" and target == "nvidia-sm120"


def _verify_launch_section(artifact, manifest, module, sections, records, *, required):
    section = sections.get(SECTION_NAME)
    codegen = manifest.get("codegen")
    if not isinstance(codegen, Mapping):
        raise ArtifactError("Executable package ABI has no codegen descriptor.")
    if not required and section is None and DIGEST_FIELD not in codegen:
        return None
    if section is None or DIGEST_FIELD not in codegen:
        raise ArtifactError("Executable artifact is missing required abi.programs launch attestation.")
    message = "Program options/resources differ from the rebuilt typed package ABI."
    if section.kind != SECTION_KIND:
        raise ArtifactError(message)
    verify_launch_identity(codegen, module, message=message)
    if "sequence_launch_plan" in codegen:
        from flagmega.abi.programs.sequence_launch import SequenceLaunchPlan

        SequenceLaunchPlan.verified(codegen)
    try:
        payload = resolve_artifact_path(artifact, section.path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != section.sha256:
            raise ArtifactError("Program launch ABI section changed while reading.")
        facts = strict_json_loads(payload)
    except (OSError, ValueError) as error:
        raise ArtifactError("Cannot read the program launch ABI section.") from error
    if not isinstance(facts, dict):
        raise ArtifactError("Invalid program launch ABI section.")
    q8_sources = facts.pop("q8_sources", None)
    if facts != launch_facts(codegen, module.semantic_hash):
        raise ArtifactError("Program options/resources differ from the rebuilt typed package ABI.")
    if codegen.get("q8_schedule") is not None and q8_sources != {
        record["symbol"]: record["source_sha256"] for record in records
    }:
        raise ArtifactError("Artifact Q8_0 source differs from the resolved schedule.")
    return codegen[DIGEST_FIELD]


def _image_kind(digest_kind):
    if digest_kind == SOURCE_LAYOUT_DIGEST:
        return "rdata.image/v3"
    return "rdata.image/v2" if digest_kind in RDATA_COMPOSITE_DIGEST_KINDS else "rdata.image/v1"


def _verify_codegen_artifact(artifact, manifest, module, backend_name, sections):
    codegen = manifest.get("codegen")
    if not isinstance(codegen, Mapping):
        raise ArtifactError("Executable artifact must contain a codegen descriptor.")
    if not str(codegen.get("kind", "")) or not str(codegen.get("symbol", "")):
        raise ArtifactError("Artifact codegen descriptor requires non-empty kind and symbol.")
    if backend_name == "triton":
        if "source" in codegen or "source_sha256" in codegen or "codegen.source" in sections:
            raise ArtifactError(
                "Triton artifacts use split program_sources and must not carry an aggregated codegen.source file."
            )
        validate_layout_section(artifact, codegen, sections, manifest["semantic_hash"])
    else:
        source = sections["codegen.source"]
        if str(codegen.get("source")) != source.path or codegen.get("source_sha256") != source.sha256:
            raise ArtifactError("Artifact codegen descriptor does not match its source section.")
        if codegen.get("triton_readonly_layout") is not None or "codegen.readonly_layout" in sections:
            raise ArtifactError("Readonly layout section requires the Triton codegen backend.")
    records = verify_program_source_sections(codegen, sections, supported=backend_name == "triton")
    if backend_name == "triton" and not records:
        raise ArtifactError("Executable Triton artifact must declare split program_sources.")
    if backend_name == "cpp":
        if codegen.get("library") is None:
            if "codegen.library" in sections or codegen.get("library_sha256") is not None:
                raise ArtifactError("Source-only C++ artifact must not carry a library section.")
        else:
            require_sections(sections, {"codegen.library": "codegen.cpp-library/v1"})
            library = sections["codegen.library"]
            if codegen.get("library") != library.path or codegen.get("library_sha256") != library.sha256:
                raise ArtifactError("Artifact codegen descriptor does not match its built library section.")
    if any("q8_schedule" in scope for scope in (manifest.get("metadata", {}), module.metadata, codegen)):
        schedule = plain_package_value(module.metadata.get("q8_schedule"))
        if (
            backend_name != "triton"
            or schedule is None
            or schedule != codegen.get("q8_schedule")
            or schedule != manifest.get("metadata", {}).get("q8_schedule")
        ):
            raise ArtifactError("Artifact Q8_0 schedule does not match its final IR or renderer.")
    return records


def verify_executable(
    artifact, manifest, module, backend_name, sections, backend=None, *,
    trust_verified=False, allow_retired_source_imports=False,
):
    records = _verify_codegen_artifact(artifact, manifest, module, backend_name, sections)
    package = _verify_executable_abi(
        artifact, manifest, module, backend_name, sections, records,
        trust_verified=trust_verified,
        allow_retired_source_imports=allow_retired_source_imports,
        backend=backend,
    )
    if backend is not None and not trust_verified:
        backend.verify_manifest_codegen(artifact, manifest, sections)
        verify_module = getattr(backend, "verify_artifact_module", None)
        if verify_module is not None:
            verify_module(artifact, manifest, module)
    return package


def _verify_executable_abi(
    artifact, manifest, module, backend_name, sections, records, *,
    trust_verified=False, allow_retired_source_imports=False, backend=None,
):
    section = sections.get(PACKAGE_ABI_SECTION)
    codegen = manifest["codegen"]
    builtin = backend_name in _BUILTIN_SOURCE_KINDS
    if builtin and (manifest.get("package_abi") != PACKAGE_ABI_SECTION or section is None):
        raise ArtifactError("Executable artifact is missing required abi.package section.")
    if section is None:
        if not trust_verified:
            _verify_launch_section(artifact, manifest, module, sections, records, required=False)
        return None
    try:
        if backend_name == "cpp":
            verify_native_build(codegen, target=str(manifest.get("target", "")))
        if section.kind != "abi.package/v1":
            raise ArtifactError("Invalid execution package ABI section kind.")
        raw_data = strict_json_loads(resolve_artifact_path(artifact, section.path).read_bytes())
        parsed_abi = ExecutionPackageDescriptor.from_data(raw_data)
        if trust_verified:
            if not builtin:
                return None
            launch_section = sections.get(SECTION_NAME)
            if launch_section is None or DIGEST_FIELD not in codegen:
                raise ArtifactError("Executable artifact is missing required abi.programs launch attestation.")
            if launch_section.kind != SECTION_KIND:
                raise ArtifactError("Program options/resources differ from the rebuilt typed package ABI.")
            return VerifiedExecutionPackage(parsed_abi, codegen[DIGEST_FIELD])
        data = parsed_abi.to_data()
        verify_package_abi = getattr(backend, "verify_package_abi", None)
        if verify_package_abi is not None and verify_package_abi(manifest, module, data):
            abi = parsed_abi
        else:
            abi = describe_execution_package(
                module,
                pool_function_arguments=False if backend_name == "cpp" else None,
            )
            if data != abi.to_data():
                raise ArtifactError("Execution package ABI differs from the artifact IR launch contract.")
            if builtin:
                verify_launch_resources(codegen, abi, backend=backend_name)
        digest = _verify_launch_section(artifact, manifest, module, sections, records, required=builtin)
        if not builtin:
            return None
        package = VerifiedExecutionPackage(abi, digest)
        if backend_name == "triton":
            verify_triton_programs(codegen, module, abi)
            verify_q8_schedule(module, abi, codegen)
            verify_triton_source(
                artifact, codegen, records, module, abi,
                allow_retired_source_imports=allow_retired_source_imports,
            )
        elif backend_name == "cpp" and ("cpp_programs" in codegen or abi.package_plan.get("programs")):
            verify_native_programs(codegen, module, package=package)
        return package
    except (OSError, KeyError, TypeError, ValueError, CodegenError, IRVerificationError) as error:
        raise ArtifactError(f"Invalid executable ABI: {error}") from error


def _readonly_required_sections(descriptor):
    return {"rdata.index": "rdata.index/v1", "rdata.image": _image_kind(descriptor.get("digest_kind"))}


def _verify_executable_source_sections(codegen_backend, manifest, backend, by_name, required):
    if codegen_backend == "triton":
        if "codegen.source" in by_name:
            raise ArtifactError(
                "Triton artifacts use split program_sources and must not carry an aggregated codegen.source."
            )
        if not any(name.startswith("codegen.program.") for name in by_name):
            raise ArtifactError("Executable Triton artifact has no codegen.program.* sections.")
        if backend is not None:
            require_sections(by_name, backend.required_sections(manifest))
        return
    source = by_name.get("codegen.source")
    if source is None:
        raise ArtifactError("Executable artifact has no codegen.source section.")
    required["codegen.source"] = _BUILTIN_SOURCE_KINDS.get(codegen_backend, source.kind)
    if backend is not None:
        required["codegen.source"] = backend.source_section_kind
        require_sections(by_name, backend.required_sections(manifest))


def _verify_artifact_section_contract(rdata_descriptor, manifest, backend, by_name):
    required = {"ir.python": "ir.python/v1", "ir.text": "ir.text/v1"}
    if rdata_descriptor is not None:
        if not isinstance(rdata_descriptor, Mapping):
            raise ArtifactError("Artifact rdata descriptor must be an object or null.")
        required.update(_readonly_required_sections(rdata_descriptor))
    codegen_backend = manifest.get("codegen_backend")
    if not isinstance(codegen_backend, str) or not codegen_backend:
        raise ArtifactError("Artifact manifest must declare a non-empty codegen_backend.")
    if backend is not None and backend.name != codegen_backend:
        raise ArtifactError(f"Codegen backend {backend.name!r} does not match artifact backend {codegen_backend!r}.")
    status = manifest.get("status")
    if not isinstance(status, str) or status not in {"executable", "compiler_ir"}:
        raise ArtifactError(f"Unsupported artifact status {status!r}.")
    if status == "executable":
        _verify_executable_source_sections(codegen_backend, manifest, backend, by_name, required)
    if status == "executable" and codegen_backend in _BUILTIN_SOURCE_KINDS:
        if manifest.get("package_abi") != PACKAGE_ABI_SECTION:
            raise ArtifactError("Executable artifact manifest must declare package_abi.")
        required.update({PACKAGE_ABI_SECTION: "abi.package/v1", SECTION_NAME: SECTION_KIND})
    elif "package_abi" in manifest:
        if manifest["package_abi"] != PACKAGE_ABI_SECTION or status != "executable":
            raise ArtifactError("Invalid execution package ABI section reference.")
        required["abi.package"] = "abi.package/v1"
    require_sections(by_name, required)
    if str(manifest.get("final_ir")) != by_name["ir.python"].path:
        raise ArtifactError("Artifact final_ir does not identify the ir.python section.")
    if str(manifest.get("final_text")) != by_name["ir.text"].path:
        raise ArtifactError("Artifact final_text does not identify the ir.text section.")
    return status, codegen_backend


def _verify_readonly_artifact_sections(rdata, by_name, artifact, module, verify_rdata_payload):
    if rdata is not None:
        if not isinstance(rdata, Mapping):
            raise ArtifactError("Artifact rdata descriptor must be an object or null.")
        if str(rdata.get("index")) != by_name["rdata.index"].path:
            raise ArtifactError("Artifact rdata index path does not match its section.")
        if str(rdata.get("image")) != by_name["rdata.image"].path:
            raise ArtifactError("Artifact rdata image path does not match its section.")
        index = verify_rdata(
            resolve_artifact_path(artifact, by_name["rdata.index"].path).parent,
            module=module,
            verify_image_bytes=verify_rdata_payload,
        )
        if index["sha256"] != rdata.get("sha256") or index["nbytes"] != rdata.get("nbytes"):
            raise ArtifactError("FlagMega artifact rdata summary does not match its verified index.")
        if index.get("digest_kind", "sha256") != rdata.get("digest_kind", "sha256"):
            raise ArtifactError("FlagMega artifact rdata digest kind does not match its verified index.")
        image_section = by_name["rdata.image"]
        expected_kind = _image_kind(index.get("digest_kind"))
        if image_section.kind != expected_kind:
            raise ArtifactError("FlagMega artifact rdata image section digest kind does not match its index.")
        if index["sha256"] != image_section.sha256 or index["nbytes"] != image_section.nbytes:
            raise ArtifactError("FlagMega artifact rdata image section does not match its verified index.")
        source_sections = {name: section for name, section in by_name.items() if section.kind == "rdata.source/v1"}
        expected_sources = {
            f"rdata.source.{i}": source
            for i, source in enumerate(index.get("sources", []))
            if "external" not in source
        }
        if set(source_sections) != set(expected_sources):
            raise ArtifactError("FlagMega artifact source sections do not cover its rdata snapshots.")
        for name, source in expected_sources.items():
            section = source_sections[name]
            if (
                section.path != f"assets/{source['path']}"
                or section.nbytes != source["nbytes"]
                or section.sha256 != source["sha256"]
            ):
                raise ArtifactError("FlagMega artifact source section differs from its rdata index.")
        return index
    return None


def _load_ir(path: Path, *, verify: bool = True) -> IRModule:
    try:
        return load_module(path, verify=verify)
    except ArtifactError:
        raise
    except Exception as error:
        raise ArtifactError(f"Cannot load artifact IR {path}: {error}.") from error


def _verify_manifest_module_contract(
    manifest: Mapping[str, object], module: IRModule, *, trust_verified: bool = False,
) -> None:
    if not trust_verified and module.semantic_hash != manifest.get("semantic_hash"):
        raise ArtifactError("FlagMega artifact semantic hash does not match final IR.")
    for field, actual in (("entry", module.entry), ("dialect", module.dialect), ("stage", module.stage)):
        if manifest.get(field) != actual:
            raise ArtifactError(f"Artifact {field} does not match final IR.")
    target = manifest.get("target")
    if not isinstance(target, str) or not target:
        raise ArtifactError("Artifact target must be a non-empty string.")
    if target == "cpu-aarch64":
        metadata = manifest.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ArtifactError("CPU Artifact requires final IR metadata.")
        for key in ("execution_policy", "worker_count"):
            if key in module.metadata and metadata.get(key) != module.metadata.get(key):
                raise ArtifactError(f"CPU Artifact metadata {key} does not match final IR.")
        codegen = manifest.get("codegen")
        contract = codegen.get("cpu_execution") if isinstance(codegen, Mapping) else None
        if isinstance(contract, Mapping):
            policy = contract.get("execution_policy")
            expected_policy = module.metadata.get("execution_policy", "emulated-grid/v1")
            if policy != expected_policy:
                raise ArtifactError("CPU Artifact execution policy does not match final IR.")
            worker_count = contract.get("worker_count", 0)
            if worker_count != module.metadata.get("worker_count", 0):
                raise ArtifactError("CPU Artifact worker_count does not match final IR.")
            if contract.get("weight_quantization") != module.metadata.get("weight_quantization"):
                raise ArtifactError("CPU Artifact weight quantization does not match final IR.")
    if not trust_verified and manifest.get("abi") != module_abi(module):
        raise ArtifactError("Artifact runtime ABI does not match final IR functions and types.")


__all__ = [
    "ARTIFACT_VERSION",
    "ARTIFACT_VERSION_V3",
    "PACKAGE_ABI_SECTION",
    "_BUILTIN_SOURCE_KINDS",
    "_image_kind",
    "_load_ir",
    "_supports_expert_bank",
    "_verify_artifact_section_contract",
    "_verify_manifest_module_contract",
    "_verify_readonly_artifact_sections",
    "verify_executable",
]
