# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic readonly-data image packing for bufferized FlagMega IR."""

from __future__ import annotations

import hashlib as hashlib
import os as os
import shutil as shutil
from pathlib import Path as Path

from flagmega.artifacts.rdata_reader import _BoundedStream as _BoundedStream
from flagmega.artifacts.rdata_reader import _chunk_segment_digest as _chunk_segment_digest
from flagmega.artifacts.rdata_reader import _FileWindow as _FileWindow
from flagmega.artifacts.rdata_reader import _segment_content_digest as _segment_content_digest
from flagmega.artifacts.rdata_reader import _segment_digests as _segment_digests
from flagmega.artifacts.rdata_reader import _stream_digest as _stream_digest
from flagmega.artifacts.rdata_reader import _verify_chunk_hashes as _verify_chunk_hashes
from flagmega.artifacts.rdata_reader import _verify_image_hashes as _verify_image_hashes
from flagmega.artifacts.rdata_reader import read_rdata_index as read_rdata_index
from flagmega.artifacts.rdata_reader import verify_rdata as verify_rdata
from flagmega.artifacts.rdata_writer import _pack_rdata_uncached as _pack_rdata_uncached
from flagmega.artifacts.rdata_writer import _source_tensor as _source_tensor
from flagmega.artifacts.rdata_writer import (
    iter_numpy_materialized_constant_assets as iter_numpy_materialized_constant_assets,
)
from flagmega.artifacts.rdata_writer import materialize_numpy_recipe as materialize_numpy_recipe
from flagmega.artifacts.rdata_writer import pack_rdata as pack_rdata
from flagmega.artifacts.readonly.rdata_cache import _load_rdata_cache_entry as _load_rdata_cache_entry
from flagmega.artifacts.readonly.rdata_cache import _rdata_cache_key as _rdata_cache_key
from flagmega.artifacts.readonly.rdata_cache import _rdata_cache_key_data as _rdata_cache_key_data
from flagmega.artifacts.readonly.rdata_cache import _verified_snapshot_identity as _verified_snapshot_identity
from flagmega.artifacts.readonly.rdata_index import _HASH_CHUNK_BYTES as _HASH_CHUNK_BYTES
from flagmega.artifacts.readonly.rdata_index import RDATA_CACHE_SCHEMA as RDATA_CACHE_SCHEMA
from flagmega.artifacts.readonly.rdata_index import RDATA_CHUNK_DIGEST_KIND as RDATA_CHUNK_DIGEST_KIND
from flagmega.artifacts.readonly.rdata_index import RDATA_COMPOSITE_DIGEST_KINDS as RDATA_COMPOSITE_DIGEST_KINDS
from flagmega.artifacts.readonly.rdata_index import RDATA_INDEX_SCHEMA as RDATA_INDEX_SCHEMA
from flagmega.artifacts.readonly.rdata_index import RDATA_INDEX_SCHEMA_V1 as RDATA_INDEX_SCHEMA_V1
from flagmega.artifacts.readonly.rdata_index import RDATA_INDEX_SCHEMA_V2 as RDATA_INDEX_SCHEMA_V2
from flagmega.artifacts.readonly.rdata_index import RDATA_INDEX_SCHEMA_V3 as RDATA_INDEX_SCHEMA_V3
from flagmega.artifacts.readonly.rdata_index import RDATA_MATERIALIZER_ABI as RDATA_MATERIALIZER_ABI
from flagmega.artifacts.readonly.rdata_index import RDATA_SEGMENT_DIGEST_KIND as RDATA_SEGMENT_DIGEST_KIND
from flagmega.artifacts.readonly.rdata_index import _checkpoint_storage_key as _checkpoint_storage_key
from flagmega.artifacts.readonly.rdata_index import write_json_atomic as write_json_atomic
from flagmega.artifacts.readonly.rdata_segments import _extract_local_shard as _extract_local_shard
from flagmega.artifacts.readonly.rdata_segments import _recipe_storage_budget as _recipe_storage_budget
from flagmega.artifacts.readonly.rdata_validation import _tensor_buffer as _tensor_buffer
from flagmega.artifacts.relocate import _hash_zeros as _hash_zeros
from flagmega.artifacts.relocate import _MappedChunkWriter as _MappedChunkWriter
from flagmega.artifacts.relocate import _pack_with_post_hash as _pack_with_post_hash
from flagmega.artifacts.relocate import _StripedImage as _StripedImage
from flagmega.artifacts.relocate import _write_all as _write_all
from flagmega.artifacts.relocate import _write_rdata_range as _write_rdata_range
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
from flagmega.io.file_integrity import clone_file as _clone_file
from flagmega.io.file_integrity import (
    fcntl as fcntl,
)
from flagmega.io.file_integrity import hash_file as hash_file
from flagmega.ir.schemas.pinned_readonly import is_readonly_view as _aliases_rdata_owner

__all__ = ["_aliases_rdata_owner", "_clone_file", "pack_rdata", "read_rdata_index", "verify_rdata"]
