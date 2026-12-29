# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify native C++ serving programs, libraries, state, and readonly splits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.manifest import resolve_artifact_path
from flagmega.artifacts.core.types import VerifiedCppProgram, VerifiedCppProgramBundle
from flagmega.artifacts.host_staging.staging import _validate_descriptor, verify_host_staging_abi
from flagmega.artifacts.serve.backends.cpp.state import (
    _extract_program_state_signature,
    _validate_cpp_bundle_compatibility,
)
from flagmega.artifacts.serve.manifest import SERVE_ARTIFACT_SCHEMA, ServeIRModuleProxy, _validate_prog_id
from flagmega.artifacts.serve.staging import build_serve_buckets
from flagmega.errors import ArtifactError


def _is_riscv_elf_header(header: bytes) -> bool:
    elf_type = int.from_bytes(header[16:18], "little")
    return (
        len(header) >= 64
        and header[:7] == b"\x7fELF\x02\x01\x01"
        and int.from_bytes(header[18:20], "little") == 243
        and elf_type == 3
    )


def _verify_serve_cpp_libraries(root: Path, manifest: Mapping[str, Any], files: Mapping[str, Any]) -> None:
    entries = manifest.get("programs", manifest.get("buckets", (manifest,)))
    target = str(manifest.get("target") or "")
    for entry in entries:
        codegen = entry.get("codegen") or {}
        lib = codegen.get("library")
        if not isinstance(lib, str) or lib not in files:
            raise ArtifactError(f"Serve C++ artifact is missing verified library entry {lib!r}.")
        if target == "spacemit-k3":
            lib_path = resolve_artifact_path(root, lib)
            with lib_path.open("rb") as handle:
                if lib_path.name != "libflagmega_generated.so" or not _is_riscv_elf_header(handle.read(64)):
                    raise ArtifactError("SpacemiT K3 serve artifact requires an ELF64 RISC-V shared library.")


def _verify_cpp_codegen_descriptor(codegen: Any, files: Mapping[str, Any], context: str) -> None:
    if not isinstance(codegen, Mapping):
        raise ArtifactError(f"{context} is missing its codegen descriptor.")
    lib_rel = str(codegen.get("library") or "")
    if not lib_rel or lib_rel not in files:
        raise ArtifactError(f"{context} is missing verified library {lib_rel!r}.")
    lib_sha = codegen.get("library_sha256")
    if not isinstance(lib_sha, str) or len(lib_sha) != 64 or lib_sha != str(files[lib_rel]["sha256"]):
        raise ArtifactError(f"{context} library {lib_rel!r} SHA-256 is missing or disagrees with files table.")
    cpp_programs = codegen.get("cpp_programs")
    if cpp_programs is not None:
        from flagmega.abi.native.program_abi import PROGRAM_SCHEMA
        from flagmega.abi.native.program_abi import identity as program_identity

        if not isinstance(cpp_programs, Mapping) or cpp_programs.get("schema") != PROGRAM_SCHEMA:
            raise ArtifactError(f"{context} cpp_programs has an unsupported or missing schema.")
        expected_plan = program_identity({k: v for k, v in cpp_programs.items() if k != "plan_sha256"})
        if cpp_programs.get("plan_sha256") != expected_plan:
            raise ArtifactError(f"{context} cpp_programs plan_sha256 does not match its manifest payload.")
        entries = cpp_programs.get("entries")
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
            raise ArtifactError(f"{context} cpp_programs must declare a non-empty entries list.")
        for entry in entries:
            if (
                not isinstance(entry, Mapping)
                or type(entry.get("entry_id")) is not int
                or not isinstance(entry.get("signature"), Sequence)
                or isinstance(entry.get("signature"), (str, bytes))
            ):
                raise ArtifactError(f"{context} cpp_programs entry is missing required entry_id or signature.")


def _verify_cpp_program_entry(
    p_data: Mapping[str, Any],
    files: Mapping[str, Any],
    *,
    target: str,
    leading_rel: str,
    leading_nbytes: int,
    leading_sha: str,
    seen_tokens: set[int],
    seen_ids: set[str],
) -> tuple[VerifiedCppProgram, int]:
    pid = _validate_prog_id(str(p_data.get("id") or ""))
    if pid in seen_ids:
        raise ArtifactError(f"C++ serve bundle has duplicate program id {pid!r}.")
    seen_ids.add(pid)
    if str(p_data.get("target") or "") != target or str(p_data.get("codegen_backend") or "") != "cpp":
        raise ArtifactError(f"C++ serve bundle program {pid!r} target/backend disagrees with bundle manifest.")
    if p_data.get("status") != "executable":
        raise ArtifactError(f"C++ serve bundle program {pid!r} must have status='executable'.")
    tokens = int(p_data.get("tokens", 0))
    if tokens <= 0 or tokens in seen_tokens:
        raise ArtifactError(f"C++ serve bundle program {pid!r} has invalid or duplicate token count {tokens}.")
    seen_tokens.add(tokens)

    _verify_cpp_codegen_descriptor(p_data.get("codegen"), files, f"C++ serve bundle program {pid!r}")

    rdata = p_data.get("rdata")
    if not isinstance(rdata, Mapping):
        raise ArtifactError(f"C++ serve bundle program {pid!r} is missing its rdata descriptor.")
    tail_rel = str(rdata.get("tail_image") or "")
    if tail_rel not in files:
        raise ArtifactError(f"C++ serve bundle is missing rdata tail {tail_rel!r} for program {pid!r}.")
    tail_nbytes = int(rdata.get("tail_nbytes", -1))
    seg_nbytes = int(rdata.get("segment_nbytes", -1))
    total_nbytes = int(rdata.get("nbytes", -1))
    if (
        str(rdata.get("leading_image") or "") != leading_rel
        or int(rdata.get("leading_nbytes", -1)) != leading_nbytes
        or str(rdata.get("leading_sha256") or "") != leading_sha
        or tail_nbytes < 0
        or tail_nbytes != int(files[tail_rel]["nbytes"])
        or str(rdata.get("tail_sha256") or "") != str(files[tail_rel]["sha256"])
        or seg_nbytes != leading_nbytes + tail_nbytes
        or total_nbytes != seg_nbytes
    ):
        raise ArtifactError(f"C++ serve bundle program {pid!r} readonly split layout is inconsistent.")

    ir_proxy = ServeIRModuleProxy(p_data["serve_ir"], p_data["serve_plan"])
    _verify_cpp_zeroed_views(ir_proxy, p_data["codegen"])
    prog_manifest = {**dict(p_data), "schema": SERVE_ARTIFACT_SCHEMA, "files": dict(files)}
    return VerifiedCppProgram(id=pid, tokens=tokens, manifest=prog_manifest, module=ir_proxy), tail_nbytes


def _verify_cpp_zeroed_views(module: ServeIRModuleProxy, codegen: Mapping[str, Any]) -> None:
    views = module.serve_buffer_plan.zeroed_views
    pending = {space for space, ranges in views.items() if ranges}
    if not pending:
        return
    for pool in codegen.get("runtime_binding", {}).get("pools", ()):
        storage = pool["storage"]
        if not views.get(storage):
            continue
        nbytes = pool["nbytes"]
        count = pool.get("scope_count", 1)
        extent = pool.get("scope_nbytes", nbytes)
        if (
            storage == "rdata"
            or pool.get("expert_bank") is not None
            or any(type(v) is not int or v <= 0 for v in (nbytes, count, extent))
            or count * extent > nbytes
            or any(view.byte_offset + view.byte_size > extent for view in views[storage])
        ):
            raise ArtifactError(f"Invalid zeroed_views pool or scope for {storage!r}.")
        pending.discard(storage)
    if pending:
        raise ArtifactError(f"Missing zeroed_views pools for {sorted(pending)}.")


def _require_cpp_bundle_staging(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest.get("host_staging"), Mapping):
        raise ArtifactError("C++ serve bundle is missing its host_staging descriptor.")


def _verify_cpp_host_staging(
    manifest: Mapping[str, Any],
    files: Mapping[str, Any],
    modules: Sequence[ServeIRModuleProxy],
) -> None:
    host_staging = manifest.get("host_staging")
    if host_staging is None:
        if any(mod.metadata.get("host_staging_tables") is not None for mod in modules):
            raise ArtifactError("Host-staged C++ serve artifact is missing its host_staging descriptor.")
        return
    if not isinstance(host_staging, Mapping):
        raise ArtifactError("C++ serve artifact host_staging descriptor must be a mapping.")
    _validate_descriptor(host_staging)
    sources = host_staging.get("sources")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or not sources:
        raise ArtifactError("C++ serve bundle host_staging descriptor must declare verified sources.")
    for source in sources:
        src_path = str(source.get("path") or "") if isinstance(source, Mapping) else ""
        if (
            not src_path
            or src_path not in files
            or int(source.get("nbytes", -1)) != int(files[src_path]["nbytes"])
            or str(source.get("sha256") or "") != str(files[src_path]["sha256"])
        ):
            raise ArtifactError(f"C++ serve bundle host_staging source {src_path!r} disagrees with files table.")
    for mod in modules:
        verify_host_staging_abi(mod, host_staging)


def _verify_single_cpp_serve_artifact(
    manifest: Mapping[str, Any],
    files: Mapping[str, Any],
) -> tuple[dict[str, Any], ServeIRModuleProxy, None]:
    _verify_cpp_codegen_descriptor(manifest.get("codegen"), files, "C++ serve artifact")
    shared_ro = manifest.get("shared_readonly")
    if "shared_readonly" in manifest or "assets/rdata.bin" in files:
        if not isinstance(shared_ro, Mapping) or not isinstance(shared_ro.get("dense_image"), str):
            raise ArtifactError("C++ serve artifact shared_readonly descriptor is missing or malformed.")
        rdata_rel = str(shared_ro["dense_image"])
        if (
            rdata_rel not in files
            or int(shared_ro.get("nbytes", -1)) != int(files[rdata_rel]["nbytes"])
            or str(shared_ro.get("sha256") or "") != str(files[rdata_rel]["sha256"])
        ):
            raise ArtifactError(f"C++ serve artifact readonly image {rdata_rel!r} disagrees with files table.")
    ir_proxy = ServeIRModuleProxy(manifest["serve_ir"], manifest["serve_plan"])
    _verify_cpp_zeroed_views(ir_proxy, manifest["codegen"])
    _verify_cpp_host_staging(manifest, files, (ir_proxy,))
    return dict(manifest), ir_proxy, None


def _verify_cpp_serve_artifact(
    manifest: Mapping[str, Any],
    files: Mapping[str, Any],
) -> tuple[dict[str, Any], ServeIRModuleProxy, Any | None]:
    if "programs" not in manifest:
        return _verify_single_cpp_serve_artifact(manifest, files)
    leading_desc = manifest.get("shared_leading_rdata")
    leading_rel = str(leading_desc.get("path") or "") if isinstance(leading_desc, Mapping) else ""
    if not leading_rel or leading_rel not in files:
        raise ArtifactError("C++ multi-program serve artifact is missing shared_leading_rdata.")
    leading_nbytes = int(leading_desc.get("nbytes", -1))
    leading_sha = str(leading_desc.get("sha256") or "")
    if (
        leading_nbytes <= 0
        or leading_nbytes != int(files[leading_rel]["nbytes"])
        or leading_sha != str(files[leading_rel]["sha256"])
    ):
        raise ArtifactError("C++ serve bundle shared_leading_rdata disagrees with files table.")

    target = str(manifest.get("target") or "")
    decode_id = str(manifest.get("decode_program_id") or "")
    verified_programs: list[VerifiedCppProgram] = []
    decode_program: VerifiedCppProgram | None = None
    seen_tokens: set[int] = set()
    seen_ids: set[str] = set()
    total_rdata_bytes = leading_nbytes
    for p_data in manifest["programs"]:
        prog, tail_nbytes = _verify_cpp_program_entry(
            p_data, files, target=target, leading_rel=leading_rel, leading_nbytes=leading_nbytes,
            leading_sha=leading_sha, seen_tokens=seen_tokens, seen_ids=seen_ids,
        )
        total_rdata_bytes += tail_nbytes
        verified_programs.append(prog)
        if prog.id == decode_id:
            decode_program = prog
    if decode_program is None or decode_program.tokens != 1 or not verified_programs:
        raise ArtifactError("C++ serve bundle has no valid T=1 decode program.")
    for key in ("semantic_hash", "launch_contract_sha256", "codegen", "serve_ir", "serve_plan"):
        if manifest.get(key) != decode_program.manifest.get(key):
            raise ArtifactError(
                f"C++ serve bundle top-level decode field {key!r} disagrees with decode program entry."
            )
    shared_ro = manifest.get("shared_readonly")
    if not isinstance(shared_ro, Mapping) or (
        str(shared_ro.get("leading_image") or "") != leading_rel
        or int(shared_ro.get("leading_nbytes", -1)) != leading_nbytes
        or str(shared_ro.get("sha256") or "") != leading_sha
        or int(shared_ro.get("nbytes", -1)) != total_rdata_bytes
    ):
        raise ArtifactError(
            "C++ serve bundle shared_readonly summary is missing or disagrees with program split sizes."
        )
    _require_cpp_bundle_staging(manifest)
    _verify_cpp_host_staging(manifest, files, tuple(prog.module for prog in verified_programs))
    _extract_program_state_signature(decode_program.module, 1, decode_program.id)
    for prog in verified_programs:
        if prog.id != decode_program.id:
            _validate_cpp_bundle_compatibility(decode_program.module, prog.module, prog.id, prog.tokens)
    return dict(manifest), decode_program.module, VerifiedCppProgramBundle(
        decode_id=decode_id, programs=tuple(verified_programs),
    )


def _verify_cpp_serve_layout(
    root: Path, manifest: Mapping[str, Any], files: Mapping[str, Any],
) -> tuple[dict[str, Any], ServeIRModuleProxy, Any | None]:
    _verify_serve_cpp_libraries(root, manifest, files)
    if "buckets" not in manifest:
        return _verify_cpp_serve_artifact(manifest, files)

    anchor, package = build_serve_buckets(manifest, None)
    proxies = []
    for bucket in package.buckets:
        codegen = bucket.manifest.get("codegen")
        _verify_cpp_codegen_descriptor(codegen, files, f"C++ serve bucket {bucket.spec.id!r}")
        _verify_cpp_zeroed_views(bucket.module, codegen)
        proxies.append(bucket.module)
    _verify_cpp_host_staging(manifest, files, tuple(proxies))
    return dict(manifest), anchor, package


def _cpp_always_hash_libraries(manifest: Mapping[str, Any]) -> frozenset[str]:
    always_hash_set: set[str] = set()
    top_codegen = manifest.get("codegen")
    if isinstance(top_codegen, Mapping) and isinstance(top_codegen.get("library"), str):
        always_hash_set.add(top_codegen["library"])
    raw_programs = manifest.get("programs")
    if isinstance(raw_programs, Sequence) and not isinstance(raw_programs, (str, bytes)):
        for prog in raw_programs:
            p_cg = prog.get("codegen") if isinstance(prog, Mapping) else None
            if isinstance(p_cg, Mapping) and isinstance(p_cg.get("library"), str):
                always_hash_set.add(p_cg["library"])
    return frozenset(always_hash_set)


__all__ = [
    "_cpp_always_hash_libraries",
    "_is_riscv_elf_header",
    "_require_cpp_bundle_staging",
    "_verify_cpp_serve_layout",
]
