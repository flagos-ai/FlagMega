# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify source signatures and materialized output lineage."""

from __future__ import annotations

import hashlib
import json
import struct

from flagmega.errors import ArtifactError, IRSchemaError, IRVerificationError
from flagmega.ir import ConstantRecipe, VectorType, verify_module
from flagmega.ir.types import data_type_from_data


def build_materialized_program(buffer, old):
    dtype = buffer.dtype
    shape = [
        *buffer.shape,
        *(dtype.lanes if isinstance(dtype, VectorType) else ()),
        (dtype.elem_type if isinstance(dtype, VectorType) else dtype).itemsize,
    ]
    return {
        "buffer": buffer.id,
        "shape": shape,
        "concat_shape": shape,
        "axis": 0,
        "operands": [
            {"key": old["output"], "source": 0, "offset": old["offset"], "nbytes": buffer.nbytes, "extent": shape[0]}
        ],
        "transforms": [],
        "ranges": [[buffer.offset, buffer.nbytes]],
    }

def _prove(module, table, old_graph):
    from flagmega.artifacts.sources.materialized_recipe import RecipeGraph, module_owners, physical, require

    plan, buffers = module_owners(module)
    current = RecipeGraph(module.constant_recipes)
    by_signature = {}
    for old in table['owners']:
        output = old['output']
        require(output in old_graph.output_recipe, 'historical output missing')
        by_signature.setdefault(old_graph.logical[output], []).append(old)
    bindings = []
    programs = []
    for buffer in buffers:
        output = buffer.weight_key
        require(output in current.output_recipe, 'current owner lacks output closure')
        matches = [b for b in by_signature.get(current.logical[output], []) if b['physical'] == physical(buffer)]
        require(bool(matches), 'no complete typed byte-equivalent output for ' + output)
        matches.sort(key=lambda b: (current.exact[output] != old_graph.exact[b['output']], b['offset'], b['id']))
        old = matches[0]
        prior = old['output']
        exact = current.exact[output] == old_graph.exact[prior]
        bindings.append({'buffer': buffer.id, 'current_output': output, 'prior_output': prior,
                         'prior_recipe': old_graph.output_recipe[prior].fingerprint,
                         'current_recipe': current.output_recipe[output].fingerprint,
                         'rule': 'exact' if exact else 'full-logical-sharded-view',
                         'current_signature': current.exact[output], 'prior_signature': old_graph.exact[prior],
                         'logical_signature': current.logical[output], 'current_views': list(current.views[output]),
                         'prior_views': list(old_graph.views[prior]), 'physical': old['physical'],
                         'prior_offset': old['offset'], 'current_offset': buffer.offset})
        programs.append(build_materialized_program(buffer, old))
    return {
        "bindings": bindings,
        "programs": programs,
        "nbytes": plan.rdata_bytes,
        "data_bytes": sum(b.nbytes for b in buffers),
        "padding_bytes": plan.rdata_bytes - sum(b.nbytes for b in buffers),
        "old_nodes": len(old_graph.nodes),
        "current_nodes": len(current.nodes),
    }

def prove_output_reuse(current_module, source):
    from flagmega.artifacts.materialized_source import VerifiedMaterializedSource
    from flagmega.artifacts.sources.materialized_recipe import _freeze, require

    require(isinstance(source, VerifiedMaterializedSource), 'unverified source object')
    source.source_file_digest(source.path)
    key = id(current_module)
    if key not in source._proofs:
        verify_module(current_module)
        source._proofs[key] = (current_module, _freeze(_prove(current_module, source.table, source.graph)))
    return source._proofs[key][1]

def _validate_embedded_lineage(table):
    """Recheck every factory evidence edge after serialization and relocation.

    Small receipt JSON is retained verbatim so its original external pin can
    be checked without dependence on JSON key ordering or the old host paths.
    Large key preimages bind through their normal canonical cache keys.
    """
    from flagmega.artifacts.sources.materialized_recipe import digest, require

    lineage = table['lineage']
    raw = lineage['evidence_json']
    anchor = lineage['lineage']
    require(
        hashlib.sha256(raw["anchor"].encode()).hexdigest() == lineage["anchor_sha256"]
        and json.loads(raw["anchor"]) == anchor,
        "embedded lineage anchor differs",
    )
    require(
        anchor.get("schema") == "flagmega.explicit-rdata-current-identity-lineage/v1"
        and anchor.get("status") == "pass",
        "unqualified embedded lineage",
    )
    for field, pin_field in (
        ("receipt", "prior_materialization"),
        ("qualification", "qualification"),
        ("cache", "current_cache_manifest"),
        ("original_cache", "prior_cache_manifest"),
    ):
        encoded = raw[field].encode()
        pin = anchor[pin_field]
        require(
            len(encoded) == pin["nbytes"]
            and hashlib.sha256(encoded).hexdigest() == pin["sha256"]
            and json.loads(raw[field]) == lineage[field],
            "embedded " + field + " pin differs",
        )
    key = table['key_data']
    prior = lineage['historical_key']
    index = table['index']
    receipt = lineage['receipt']
    qualification = lineage['qualification']
    require(digest(key) == anchor['current_cache_key'] == lineage['cache']['key'], 'embedded current cache key differs')
    require(
        digest(prior) == anchor["prior_cache_key"] == lineage["original_cache"]["key"] == receipt["cache_key"],
        "embedded historical cache key differs",
    )
    require(
        {**prior, "checkpoint": key["checkpoint"]} == key
        and {**prior["checkpoint"], "device": key["checkpoint"]["device"]} == key["checkpoint"],
        "embedded historical key relation differs",
    )
    require(
        index["sha256"]
        == anchor["image_sha256"]
        == lineage["cache"]["image_sha256"]
        == lineage["original_cache"]["image_sha256"]
        == receipt["rdata"]["sha256"],
        "embedded image digest chain differs",
    )
    require(
        index["nbytes"]
        == lineage["cache"]["image_nbytes"]
        == lineage["original_cache"]["image_nbytes"]
        == receipt["rdata"]["nbytes"]
        == lineage["source_identity"][2],
        "embedded image size chain differs",
    )
    require(lineage['source_identity'] == anchor['fresh_image_stat'], 'embedded source version differs')
    require(
        lineage["manifest"]["semantic_hash"] == receipt["semantic_hash"]
        and lineage["manifest"]["rdata"] == receipt["rdata"],
        "embedded historical artifact differs",
    )
    require(
        qualification["same_original_content"]
        and qualification["sha256"] == anchor["same_original_GGUF_sha256"] == receipt["checkpoint"]["sha256"],
        "embedded checkpoint digest differs",
    )
    require(
        qualification["identity"] == anchor["current_checkpoint_stat"]
        and qualification["path"] == key["checkpoint"]["path"],
        "embedded checkpoint identity differs",
    )
    require(
        [key["checkpoint"][k] for k in ("device", "inode", "size", "mtime_ns")] == qualification["identity"][:4],
        "checkpoint key identity differs",
    )
    require(
        lineage["cache"]["index_sha256"]
        == lineage["original_cache"]["index_sha256"]
        == anchor["prior_index"]["sha256"],
        "embedded source index pin differs",
    )

def validate_materialized_source_table(index, module):
    from flagmega.artifacts.materialized_source import SCHEMA
    from flagmega.artifacts.sources.materialized_recipe import RecipeGraph, _verify_numerical_contract, digest, require

    tables = index.get('materialized_sources')
    require(isinstance(tables, list) and len(tables) == 1, 'one materialized source required')
    table = tables[0]
    require(
        table.get("schema") == SCHEMA and table.get("source") == 0 and len(index["sources"]) == 1,
        "invalid table/source identity",
    )
    _validate_embedded_lineage(table)
    old_index = table["index"]
    key = table["key_data"]
    lineage = table["lineage"]
    require(
        old_index["schema"] == "flagmega.rdata-index/v3"
        and not old_index.get("sources")
        and old_index["digest_kind"] == "sha256",
        "recursive or nonmaterialized image",
    )
    require(
        index["sources"][0]["sha256"]
        == old_index["sha256"]
        == lineage["cache"]["image_sha256"]
        == lineage["receipt"]["rdata"]["sha256"]
        and index["sources"][0]["nbytes"] == old_index["nbytes"],
        "source image provenance changed",
    )
    require(
        digest(key) == lineage["cache"]["key"]
        and digest(lineage["historical_key"]) == lineage["original_cache"]["key"],
        "historical preimage changed",
    )
    require(key["checkpoint"] == index["materialized_checkpoint_identity"], "current checkpoint differs")
    written_index = hashlib.sha256((json.dumps(old_index, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
    require(
        written_index == lineage["cache"]["index_sha256"] == lineage["original_cache"]["index_sha256"],
        "historical index pin differs",
    )
    require({**lineage["historical_key"], "checkpoint": key["checkpoint"]} == key, "historical key relation differs")
    require(lineage["manifest"]["rdata"] == lineage["receipt"]["rdata"], "historical artifact/image differs")
    require(
        lineage["qualification"]["sha256"] == lineage["receipt"]["checkpoint"]["sha256"]
        and lineage["qualification"]["same_original_content"],
        "checkpoint content lineage differs",
    )
    try:
        graph = RecipeGraph(ConstantRecipe.from_data(recipe) for recipe in table['recipes'])
        _verify_numerical_contract(table.get('numerical_contract'))
    except (IRSchemaError, IRVerificationError, KeyError, TypeError, ValueError, OverflowError, struct.error) as error:
        raise ArtifactError(f"Materialized source: invalid typed recipe or owner storage ({error})") from error
    fingerprints = {r["output"]: r["fingerprint"] for r in key["recipes"]}
    entries = {e["buffer"]: e for e in old_index["entries"]}
    key_buffers = {b["id"]: b for b in key["buffers"]}
    require(
        len(table["owners"]) == len(entries) == len(key_buffers)
        and len({b["id"] for b in table["owners"]}) == len(entries),
        "old owner coverage differs",
    )
    for owner in table["owners"]:
        output = owner["output"]
        b = key_buffers[owner["id"]]
        e = entries[owner["id"]]
        require(
            output in graph.output_recipe and graph.output_recipe[output].fingerprint == fingerprints.get(output),
            "old output selection/fingerprint differs",
        )
        require(
            owner["offset"] == b["offset"] == e["offset"] and output == b["key"] == e["key"],
            "old output byte selection differs",
        )
        require(
            all(
                owner["physical"][field] == b[field]
                for field in (
                    "dtype",
                    "shape",
                    "strides",
                    "nbytes",
                    "storage_kind",
                    "backing_type",
                    "component_stride_bytes",
                )
            ),
            "old physical descriptor differs",
        )
        require(
            owner["physical"]["nbytes"] == e["nbytes"] and owner["offset"] + e["nbytes"] <= old_index["nbytes"],
            "old bytes out of bounds",
        )
    if module is not None:
        proof = _prove(module, table, graph)
        require(
            proof["bindings"] == table["bindings"]
            and proof["programs"] == index["programs"]
            and proof["nbytes"] == index["nbytes"],
            "current typed output/program proof differs",
        )
    else:
        require(len(table["bindings"]) == len(index["programs"]), "binding coverage differs")
    by_output = {b["output"]: b for b in table["owners"]}
    require(len(by_output) == len(table["owners"]), "duplicate historical output")
    for binding, program in zip(table["bindings"], index["programs"], strict=True):
        old = by_output.get(binding["prior_output"])
        require(
            old is not None and binding["physical"] == old["physical"] and binding["prior_offset"] == old["offset"],
            "binding old byte range differs",
        )
        require(
            binding["prior_signature"] == graph.exact[old["output"]]
            and binding["logical_signature"] == graph.logical[old["output"]],
            "binding old typed closure differs",
        )
        p = binding["physical"]
        dtype = p["dtype"]
        dt = data_type_from_data(dtype)
        shape = [
            *p["shape"],
            *(dt.lanes if isinstance(dt, VectorType) else ()),
            (dt.elem_type if isinstance(dt, VectorType) else dt).itemsize,
        ]
        expected = {
            "buffer": binding["buffer"],
            "shape": shape,
            "concat_shape": shape,
            "axis": 0,
            "operands": [
                {"key": old["output"], "source": 0, "offset": old["offset"], "nbytes": p["nbytes"], "extent": shape[0]}
            ],
            "transforms": [],
            "ranges": [[binding["current_offset"], p["nbytes"]]],
        }
        require(program == expected, "binding address program differs")
    return table
