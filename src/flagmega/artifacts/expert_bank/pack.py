# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack ModelOpt NVFP4 expert tiers directly from checkpoint shards."""

from __future__ import annotations

import hashlib
import tempfile
from contextlib import ExitStack
from pathlib import Path

from flagmega.abi.package.readonly_contract import EXPERT_BANK_FILES, EXPERT_IMAGE_ROOTS
from flagmega.artifacts.core.json_utils import canonical_json
from flagmega.artifacts.expert_bank.assets import (
    _bank_asset_records,
    _bank_sections,
    _verify_bank_images,
    read_expert_bank_assets,
)
from flagmega.artifacts.expert_bank.schema import nvfp4_bank_tables
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import file_identity
from flagmega.io.modelopt_ranges import expert_ranges
from flagmega.ir.bufferization.memory_pool import NVFP4_PACK_SCHEMA


def pack_modelopt_expert_bank(artifact, bank, checkpoint, prefix):
    """Copy the per-expert code and scale ranges into immutable packed tiers."""
    directory = Path(artifact) / "assets" / "expert-bank" / bank.manifest_sha256
    directory.parent.mkdir(parents=True, exist_ok=True)
    layout = bank.nvfp4
    keys = frozenset(checkpoint.keys)
    reuse = directory.is_dir()
    with tempfile.TemporaryDirectory(prefix=".modelopt-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "bank"
        staging.mkdir()
        checksums = [hashlib.sha256(), hashlib.sha256()]
        identities = {}
        with ExitStack() as stack:
            writers = [] if reuse else [
                stack.enter_context((staging / EXPERT_BANK_FILES[name]).open("wb"))
                for name in EXPERT_IMAGE_ROOTS
            ]
            readers = {}
            payload = bytearray(layout.slot_bytes)
            for layer in range(layout.num_layers):
                resident = frozenset(layout.resident_experts(layer))
                for expert in range(layout.num_experts):
                    tier = int(expert not in resident)
                    ranges = expert_ranges(checkpoint, prefix, layer, expert, layout.projection_shapes, keys)
                    for (offset, _, _, _), spans in zip(layout.components, ranges, strict=True):
                        for span in spans:
                            if span.path not in readers:
                                identities[span.path] = file_identity(span.path)
                                readers[span.path] = stack.enter_context(span.path.open("rb"))
                            source = readers[span.path]
                            source.seek(span.offset)
                            if source.readinto(memoryview(payload)[offset:offset + span.nbytes]) != span.nbytes:
                                raise ArtifactError(f"Short ModelOpt expert tensor read from {span.path}.")
                            offset += span.nbytes
                    if writers:
                        writers[tier].write(payload)
                    checksums[tier].update(payload)
        if any(file_identity(path) != identity for path, identity in identities.items()):
            raise ArtifactError("A ModelOpt expert source changed during packing.")
        files = {}
        for name, size, checksum in zip(
            EXPERT_IMAGE_ROOTS, (bank.resident_bytes, bank.cold_bytes), checksums, strict=True,
        ):
            file = EXPERT_BANK_FILES[name]
            files[file] = dict(bytes=size, sha256=checksum.hexdigest())
        for name, data in zip(("layer_desc", "expert_offsets"), nvfp4_bank_tables(layout), strict=True):
            file = EXPERT_BANK_FILES[name]
            (staging / file).write_bytes(data)
            files[file] = dict(
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                shape=list(bank.roots[name].shape),
                dtype="<i8",
            )
        manifest = dict(schema=NVFP4_PACK_SCHEMA, layout=layout.to_data(), files=files)
        (staging / "manifest.json").write_bytes(canonical_json(manifest))
        descriptor = _bank_asset_records(bank, manifest)
        for path in staging.iterdir():
            path.chmod(0o444)
        if not reuse:
            try:
                staging.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
                reuse = True
        if reuse:
            paths, _ = read_expert_bank_assets(artifact, descriptor, bank)
            _verify_bank_images(paths, descriptor)
    return descriptor, _bank_sections(artifact, bank, descriptor, NVFP4_PACK_SCHEMA)


__all__ = ["pack_modelopt_expert_bank"]
