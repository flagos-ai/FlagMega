# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish compiled program sources under bucket-relative artifact paths."""

from __future__ import annotations

import os
from dataclasses import replace

from flagmega.abi.programs.contracts import program_source_records
from flagmega.artifacts.core.manifest import hash_file, record_section, resolve_artifact_path
from flagmega.contracts.codegen import ArtifactSectionSpec
from flagmega.errors import ArtifactError


def _share_program(destination, source):
    digest = hash_file(source)
    relative = f"programs/{digest}{source.suffix}"
    shared = destination / relative
    shared.parent.mkdir(exist_ok=True)
    if shared.exists():
        if hash_file(shared) != digest:
            raise ArtifactError("Existing shared program source differs from its content identity.")
        source.unlink()
    else:
        os.replace(source, shared)
    return relative


def _record_codegen_sections(destination, backend, codegen, extra_sections):
    specs = list(extra_sections)
    if "source" in codegen:
        specs.insert(0, ArtifactSectionSpec("codegen.source", backend.source_section_kind, str(codegen["source"])))
    for spec in specs:
        path = resolve_artifact_path(destination, spec.relative_path)
        if spec.required or path.exists():
            yield record_section(destination, path, name=spec.name, kind=spec.kind)


def _publish_bucket_sources(destination, bucket_dir, relative, backend, codegen, extra):
    source_paths = {record["source"] for record in program_source_records(codegen)}
    if "source" in codegen:
        source_paths.add(codegen["source"])
    paths = {path: _share_program(destination, bucket_dir / path) for path in source_paths}
    if "source" in codegen:
        codegen["source"] = paths[codegen["source"]]
    if "program_sources" in codegen:
        codegen["program_sources"] = [
            {**record, "source": paths[record["source"]]} for record in program_source_records(codegen)
        ]
    if "library" in codegen:
        codegen["library"] = f"{relative}/{codegen['library']}"
    extra = tuple(
        replace(section, relative_path=paths.get(section.relative_path, f"{relative}/{section.relative_path}"))
        for section in extra
    )
    return tuple(_record_codegen_sections(destination, backend, codegen, extra))


__all__ = [
    "_publish_bucket_sources",
    "_record_codegen_sections",
    "_share_program",
]
