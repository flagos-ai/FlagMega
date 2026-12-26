# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack, publish and validate cached readonly images."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path

from flagmega.artifacts.rdata_reader import verify_rdata
from flagmega.artifacts.readonly.rdata_index import (
    _SUPPORTED_RDATA_INDEX_SCHEMAS,
    RDATA_CACHE_SCHEMA,
    RDATA_MATERIALIZER_ABI,
    write_json_atomic,
)
from flagmega.artifacts.source_layout import (
    SOURCE_LAYOUT_DIGEST,
    SOURCE_LAYOUT_SCHEMA,
    validate_source_layout,
)
from flagmega.artifacts.sources.source_verification import (
    remember_snapshot_digest,
    verified_source_digest,
)
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import (
    CheckpointStorage,
)
from flagmega.io.file_integrity import (
    _FICLONE as _FICLONE,
)
from flagmega.io.file_integrity import (
    _FICLONERANGE as _FICLONERANGE,
)
from flagmega.io.file_integrity import (
    _bind_clone_destination as _bind_clone_destination,
)
from flagmega.io.file_integrity import (
    _overlay_clone_source as _overlay_clone_source,
)
from flagmega.io.file_integrity import (
    clone_file as _clone_file,
)
from flagmega.io.file_integrity import (
    fcntl as fcntl,
)
from flagmega.io.file_integrity import (
    file_identity,
    hash_file,
)
from flagmega.ir import IRModule, verify_buffer_plan
from flagmega.ir.schemas.pinned_readonly import is_readonly_view as _aliases_rdata_owner
from flagmega.ir.types import data_type_to_data
from flagmega.ir.types.distributed_type import launch_chip_count
from flagmega.weight_quantization import (
    INT8_WEIGHT_QUANTIZATION,
    uses_int8_weights,
)


def _rdata_cache_key(module: IRModule, checkpoint: CheckpointStorage, *, source_layout=True) -> str | None:
    key_data = _rdata_cache_key_data(module, checkpoint, source_layout=source_layout)
    if key_data is None:
        return None
    encoded = json.dumps(key_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

def _rdata_cache_key_data(module: IRModule, checkpoint: CheckpointStorage, *, source_layout=True) -> dict | None:
    plan = verify_buffer_plan(module)
    buffers = sorted(
        (value for value in plan.buffers
         if value.storage == "rdata" and not _aliases_rdata_owner(value)),
        key=lambda value: (value.offset, value.id),
    )
    recipe_by_output = {
        output: recipe
        for recipe in module.constant_recipes
        for output in recipe.outputs
    }
    checkpoint_keys: set[str] = set()
    recipe_fingerprints = []
    for buffer in buffers:
        key = buffer.weight_key
        if not key:
            return None
        recipe = recipe_by_output.get(key)
        if recipe is None:
            checkpoint_keys.add(key)
            continue
        recipe_fingerprints.append({
            "output": key,
            "fingerprint": recipe.fingerprint,
        })
        checkpoint_keys.update(
            str(node.attrs["key"])
            for node in recipe.nodes
            if node.op == "builtin.weight"
        )
    identity_of = getattr(checkpoint, "cache_identity", None)
    if not callable(identity_of):
        return None
    identity = identity_of(checkpoint_keys)
    if identity is None:
        return None
    key_data = {
        "schema": RDATA_CACHE_SCHEMA,
        "materializer": RDATA_MATERIALIZER_ABI,
        **({"source_layout": SOURCE_LAYOUT_DIGEST}
           if source_layout and getattr(checkpoint, "supports_source_layout", True)
           and callable(getattr(checkpoint, "source_file_digest", None)) else {}),
        # BF16 keys stay byte-identical; only int8 packing extends the key.
        **({"weight_quantization": INT8_WEIGHT_QUANTIZATION}
           if uses_int8_weights(module) else {}),
        "alignment": plan.alignment,
        "nbytes": plan.rdata_bytes,
        "chip_count": launch_chip_count(module),
        "buffers": [
            {
                "id": buffer.id,
                "key": buffer.weight_key,
                "dtype": data_type_to_data(buffer.dtype),
                "shape": list(buffer.shape),
                "offset": buffer.offset,
                "nbytes": buffer.nbytes,
                "strides": list(buffer.strides),
                "distributed_type": None if buffer.distributed_type is None else buffer.distributed_type.to_data(),
                "storage_kind": buffer.distributed_storage_kind.value,
                "backing_type": (None if buffer.distributed_backing_type is None
                                 else buffer.distributed_backing_type.to_data()),
                "component_stride_bytes": buffer.component_stride_bytes,
            }
            for buffer in buffers
        ],
        "recipes": sorted(
            recipe_fingerprints,
            key=lambda value: (value["output"], value["fingerprint"]),
        ),
        "checkpoint": identity,
    }
    return key_data

def _pack_rdata_cached(
    module: IRModule,
    checkpoint: CheckpointStorage,
    output_dir: str | Path,
    cache_root: Path,
    cache_key: str,
    *, readonly_source=None, require_reflink=False, source_layout=True,
) -> dict[str, object]:
    from flagmega.artifacts.rdata_writer import _pack_rdata_uncached

    cache_root.mkdir(parents=True, exist_ok=True)
    entry = cache_root / cache_key
    index = _load_rdata_cache_entry(entry, cache_key)
    if index is None:
        staging = Path(tempfile.mkdtemp(
            prefix=f".{cache_key}.",
            dir=cache_root,
        ))
        try:
            index = _pack_rdata_uncached(
                module, checkpoint, staging, source_layout=source_layout,
                readonly_source=readonly_source, require_reflink=require_reflink,
                source_snapshot_dir=Path(output_dir),
            )
            image = staging / "rdata.bin"
            index_path = staging / "rdata.index.json"
            manifest = {
                "schema": RDATA_CACHE_SCHEMA,
                "key": cache_key,
                "image_nbytes": image.stat().st_size,
                "image_sha256": index["sha256"],
                "index_sha256": hash_file(index_path),
            }
            write_json_atomic(staging / "cache.json", manifest)
            for path in (image, index_path, staging / "cache.json"):
                path.chmod(0o444)
            for source in index.get("sources", []):
                if "external" in source:
                    continue
                path = staging / source["path"]
                before = _verified_snapshot_identity(
                    path, source["sha256"], require_existing=readonly_source is not None
                )
                path.chmod(0o444)
                after = file_identity(path)
                # Freezing our freshly published snapshot changes ctime, not
                # its copied bytes. Bind the proof to its immutable version.
                if after[:4] != before[:4]:
                    raise ArtifactError(f"Readonly source snapshot changed while freezing: {path}.")
                remember_snapshot_digest(path, source["sha256"], after)
            try:
                staging.rename(entry)
            except FileExistsError as error:
                shutil.rmtree(staging)
                index = _load_rdata_cache_entry(entry, cache_key)
                if index is None:
                    raise ArtifactError(
                        f"Concurrent rdata cache entry {entry} is invalid."
                    ) from error
            else:
                staging = None
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
    if readonly_source is not None:
        from flagmega.artifacts.materialized_source import require
        require("materialized_sources" in index, "cache is not the requested verified materialized source")
        verify_rdata(entry, module=module, verify_image_bytes=False)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if require_reflink or readonly_source is not None:
        _clone_file(entry / "rdata.bin", destination / "rdata.bin", require_reflink=True)
    else:
        _clone_file(entry / "rdata.bin", destination / "rdata.bin")
    _clone_file(entry / "rdata.index.json", destination / "rdata.index.json")
    for source in index.get("sources", []):
        if "external" in source:
            continue
        target = destination / source["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        original = entry / source["path"]
        if (not require_reflink and readonly_source is None and target.is_file()
                and target.stat().st_size == source["nbytes"]
                and verified_source_digest(target, source["sha256"], hash_file) == source["sha256"]):
            continue
        before = _verified_snapshot_identity(original, source["sha256"], require_existing=readonly_source is not None)
        if require_reflink or readonly_source is not None:
            _clone_file(original, target, require_reflink=True)
        else:
            _clone_file(original, target)
        if file_identity(original) != before:
            raise ArtifactError(f"Readonly source snapshot changed while copying: {original}.")
        remember_snapshot_digest(target, source["sha256"], file_identity(target))
    return dict(index)

def _verified_snapshot_identity(path: Path, expected: str, *, require_existing=False) -> tuple[int, ...]:
    """Use an unchanged-file receipt, auditing unknown cache versions once."""
    before = file_identity(path)
    def no_fallback(path):
        raise ArtifactError(f"Readonly source has no existing file-version proof: {path}.")
    if verified_source_digest(path, expected, no_fallback if require_existing else hash_file) != expected:
        raise ArtifactError(f"Rdata source hash mismatch: {path}.")
    if file_identity(path) != before:
        raise ArtifactError(f"Readonly source snapshot changed while verifying: {path}.")
    return before

def _load_rdata_cache_entry(
    entry: Path,
    cache_key: str,
) -> dict[str, object] | None:
    manifest_path = entry / "cache.json"
    index_path = entry / "rdata.index.json"
    image_path = entry / "rdata.bin"
    if not (manifest_path.is_file() and index_path.is_file() and image_path.is_file()):
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(manifest, Mapping)
        or not isinstance(index, dict)
        or manifest.get("schema") != RDATA_CACHE_SCHEMA
        or manifest.get("key") != cache_key
        or index.get("schema") not in _SUPPORTED_RDATA_INDEX_SCHEMAS
        or manifest.get("image_nbytes") != image_path.stat().st_size
        or manifest.get("image_nbytes") != index.get("nbytes")
        or manifest.get("image_sha256") != index.get("sha256")
        or manifest.get("index_sha256") != hash_file(index_path)
    ):
        return None
    if index.get("schema") == SOURCE_LAYOUT_SCHEMA:
        try:
            validate_source_layout(entry, index, None, segment=None, verify_bytes=False)
        except (ArtifactError, OSError, TypeError, ValueError):
            return None
    return index
