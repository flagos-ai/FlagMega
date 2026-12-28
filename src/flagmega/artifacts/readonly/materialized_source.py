# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verified reuse of complete, previously materialized readonly outputs."""

from __future__ import annotations

import hashlib
from pathlib import Path

from flagmega.artifacts.core.verification import file_identity
from flagmega.artifacts.readonly.cache import _load_rdata_cache_entry, _rdata_cache_key_data
from flagmega.artifacts.readonly.materialized_lineage import (
    _validate_embedded_lineage,
)
from flagmega.artifacts.readonly.materialized_lineage import (
    build_materialized_program as build_materialized_program,
)
from flagmega.artifacts.readonly.materialized_lineage import (
    prove_output_reuse as prove_output_reuse,
)
from flagmega.artifacts.readonly.materialized_lineage import (
    validate_materialized_source_table as validate_materialized_source_table,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    _TOKEN,
    _verify_numerical_contract,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    SCHEMA as SCHEMA,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    RecipeGraph as RecipeGraph,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    VerifiedMaterializedSource as VerifiedMaterializedSource,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    _dense_type as _dense_type,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    digest as digest,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    module_owners as module_owners,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    numerical_contract as numerical_contract,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    physical as physical,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    read_pinned_json as read_pinned_json,
)
from flagmega.artifacts.readonly.materialized_recipe import (
    require as require,
)
from flagmega.artifacts.readonly.reader import verify_rdata
from flagmega.errors import ArtifactError
from flagmega.ir import verify_module


def verify_materialized_source(prior_module, checkpoint, *, lineage_pin, prior_manifest_pin):
    """Admit existing qualified normal-writer lineage, never (path,digest) trust."""
    verify_module(prior_module)
    lineage = read_pinned_json(lineage_pin)
    require(
        lineage.get("schema") == "flagmega.explicit-rdata-current-identity-lineage/v1"
        and lineage.get("status") == "pass",
        "unknown qualified lineage",
    )
    receipt = read_pinned_json(lineage["prior_materialization"])
    qualification = read_pinned_json(lineage["qualification"])
    manifest = read_pinned_json(prior_manifest_pin)
    key = read_pinned_json(lineage["current_key_data"])
    historical_key = read_pinned_json(lineage["reconstructed_historical_key_data"])
    require(
        digest(key) == lineage["current_cache_key"]
        and digest(historical_key) == lineage["prior_cache_key"] == receipt["cache_key"],
        "cache preimage mismatch",
    )
    require({**historical_key, "checkpoint": key["checkpoint"]} == key, "historical noncheckpoint preimage changed")
    before = historical_key["checkpoint"]
    after = key["checkpoint"]
    require({**before, "device": after["device"]} == after, "unsupported checkpoint identity change")
    require(
        qualification["same_original_content"]
        and qualification["sha256"] == lineage["same_original_GGUF_sha256"] == receipt["checkpoint"]["sha256"],
        "checkpoint content qualification differs",
    )
    require(
        list(file_identity(Path(qualification["path"])))
        == qualification["identity"]
        == lineage["current_checkpoint_stat"],
        "current checkpoint version differs",
    )
    require(_rdata_cache_key_data(prior_module, checkpoint) == key, "prior typed module does not reproduce key data")
    original_index = read_pinned_json(lineage["prior_index"])
    original_cache = read_pinned_json(lineage["prior_cache_manifest"])
    cache_manifest = read_pinned_json(lineage["current_cache_manifest"])
    entry = Path(lineage["current_cache_manifest"]["path"]).parent
    index = _load_rdata_cache_entry(entry, lineage["current_cache_key"])
    require(
        index == original_index
        and index is not None
        and index["schema"] == "flagmega.rdata-index/v3"
        and not index.get("sources")
        and index["digest_kind"] == "sha256",
        "source must be ordinary fully materialized v3",
    )
    require(
        original_cache["key"] == lineage["prior_cache_key"]
        and original_cache["index_sha256"] == lineage["prior_index"]["sha256"],
        "original cache/index link differs",
    )
    require(
        cache_manifest["image_sha256"]
        == original_cache["image_sha256"]
        == receipt["rdata"]["sha256"]
        == index["sha256"]
        == lineage["image_sha256"],
        "image digest lineage differs",
    )
    require(
        manifest["semantic_hash"] == prior_module.semantic_hash == receipt["semantic_hash"]
        and manifest["rdata"] == receipt["rdata"],
        "prior artifact does not bind module/image",
    )
    final = next(s for s in manifest["sections"] if s["path"] == manifest["final_ir"])
    final_path = Path(prior_manifest_pin["path"]).parent / manifest["final_ir"]
    require(hashlib.sha256(final_path.read_bytes()).hexdigest() == final["sha256"], "prior final IR section changed")
    path = entry / "rdata.bin"
    identity = file_identity(path)
    require(
        list(identity) == lineage["fresh_image_stat"]
        and identity[2] == index["nbytes"]
        and not path.stat().st_mode & 0o222,
        "unproved or writable source image version",
    )
    verify_rdata(entry, module=prior_module, verify_image_bytes=False)
    contract = numerical_contract()
    source_tree = Path(receipt["source_tree"])
    source_candidates = (
        source_tree / "python/triton/flagmega",
        source_tree / "python/flagtree/flagmega",
        source_tree / "src/flagmega",
    )
    historical_source = next((candidate for candidate in source_candidates if candidate.is_dir()), None)
    require(historical_source is not None, "historical numerical source package is missing")
    _, owners = module_owners(prior_module)
    graph = RecipeGraph(prior_module.constant_recipes)
    owner_records = [
        {"id": b.id, "output": b.weight_key, "offset": b.offset, "physical": physical(b)} for b in owners
    ]
    try:
        _verify_numerical_contract(numerical_contract(historical_source))
    except ArtifactError as error:
        raise ArtifactError(f"Materialized source: historical numerical definitions differ ({error})") from error
    table = {
        "schema": SCHEMA,
        "source": 0,
        "index": index,
        "key_data": key,
        "recipes": graph.data,
        "numerical_contract": contract,
        "lineage": {
            "anchor_sha256": lineage_pin["sha256"],
            "receipt": receipt,
            "manifest": {k: manifest[k] for k in ("semantic_hash", "rdata", "final_ir")},
            "cache": cache_manifest,
            "original_cache": original_cache,
            "historical_key": historical_key,
            "qualification": qualification,
            "source_identity": list(identity),
            "lineage": lineage,
            "evidence_json": {
                "anchor": Path(lineage_pin["path"]).read_text(),
                "receipt": Path(lineage["prior_materialization"]["path"]).read_text(),
                "qualification": Path(lineage["qualification"]["path"]).read_text(),
                "cache": Path(lineage["current_cache_manifest"]["path"]).read_text(),
                "original_cache": Path(lineage["prior_cache_manifest"]["path"]).read_text(),
            },
        },
        "owners": owner_records,
    }
    _validate_embedded_lineage(table)
    return VerifiedMaterializedSource(
        _TOKEN,
        path=path,
        identity=identity,
        table=table,
        graph=graph,
        owners=owners,
        checkpoint_identity=key["checkpoint"],
    )


__all__ = [
    "SCHEMA",
    "RecipeGraph",
    "VerifiedMaterializedSource",
    "_dense_type",
    "build_materialized_program",
    "digest",
    "module_owners",
    "numerical_contract",
    "physical",
    "prove_output_reuse",
    "read_pinned_json",
    "require",
    "validate_materialized_source_table",
    "verify_materialized_source",
]
