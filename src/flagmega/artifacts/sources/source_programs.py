# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and snapshot byte-address programs for source-backed readonly data."""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path

from flagmega.artifacts.manifest import hash_file
from flagmega.artifacts.sources.source_verification import (
    file_identity,
    remember_snapshot_digest,
    verified_source_digest,
)
from flagmega.errors import ArtifactError
from flagmega.ir import VectorType
from flagmega.ir.bufferization.contracts import expert_pack_layer_encodings as expert_pack_layer_encodings
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.core import get_definition, tensor_nbytes
from flagmega.ir.types.distributed_inference import tensor_of


def _physical_byte_shape(value_type):
    tensor = tensor_of(value_type)
    dtype = tensor.dtype
    scalar = dtype.elem_type if isinstance(dtype, VectorType) else dtype
    return [*(dim.fixed_value for dim in tensor.shape),
            *(dtype.lanes if isinstance(dtype, VectorType) else ()), scalar.itemsize]

def _strip_views(nodes, node):
    seen = set()
    while node.id not in seen:
        seen.add(node.id)
        if has_ops(node.attrs):
            return None
        if node.op in {"builtin.weight", "tensors.concat"}:
            return node
        if node.op == "tensors.repack" and "dtype" in node.attrs:
            node = nodes[node.inputs[0]]
            continue
        contracts = get_definition(node.op).byte_preserving_input_parameters
        if len(contracts) != 1:
            return None
        source = contracts[0].read(node.inputs)
        if not isinstance(source, str) or source not in nodes:
            return None
        node = nodes[source]
    return None

def _strides(shape):
    return [prod(shape[axis + 1:]) for axis in range(len(shape))]

def _output_source(nodes, node):
    """Compose byte views and dense permutations without evaluating values."""
    transforms = []
    seen = set()
    while node.id not in seen:
        seen.add(node.id)
        if has_ops(node.attrs):
            return None, []
        if node.op in {"builtin.weight", "tensors.concat"}:
            return node, transforms
        if node.op == "tensors.permute" or (node.op == "tensors.repack" and "lanes" in node.attrs):
            source = nodes[node.inputs[0]]
            tensor = tensor_of(source.type)
            input_shape = _physical_byte_shape(source.type)
            if node.op == "tensors.permute":
                permutation = [*node.attrs["axes"], *range(tensor.rank, len(input_shape))]
                expanded = input_shape
            else:
                from flagmega.ir.types.vector_storage import _pack_axes
                lanes = tuple(node.attrs["lanes"])
                axes = _pack_axes(node.attrs, len(lanes), tensor.rank)
                expanded, outer, lane_positions = [], [], {}
                for axis in range(tensor.rank):
                    factors = [(i, lane) for i, (packed_axis, lane) in enumerate(zip(axes, lanes, strict=True))
                               if packed_axis == axis]
                    outer.append(len(expanded))
                    expanded.append(input_shape[axis] // prod(lane for _, lane in factors))
                    for i, lane in factors:
                        lane_positions[i] = len(expanded)
                        expanded.append(lane)
                trailing = list(range(len(expanded), len(expanded) + len(input_shape) - tensor.rank))
                expanded.extend(input_shape[tensor.rank:])
                permutation = [*outer, *(lane_positions[i] for i in range(len(lanes))), *trailing]
            strides = _strides(expanded)
            transforms.append({"shape": _physical_byte_shape(node.type),
                               "source_strides": [strides[axis] for axis in permutation]})
            node = source
            continue
        if node.op == "tensors.repack" and "dtype" in node.attrs:
            node = nodes[node.inputs[0]]
            continue
        contracts = get_definition(node.op).byte_preserving_input_parameters
        if len(contracts) != 1:
            return None, []
        source_id = contracts[0].read(node.inputs)
        if not isinstance(source_id, str) or source_id not in nodes:
            return None, []
        node = nodes[source_id]
    return None, []

def build_program(buffer, nodes, output, range_getter):
    """Prove that the complete output is an address-only source composition."""
    node, transforms = _output_source(nodes, nodes[output])
    if node is None:
        return None
    shape = _physical_byte_shape(node.type)
    if any(value <= 0 for value in shape):
        return None
    if node.op == "tensors.concat":
        axis = int(node.attrs["axis"]) % tensor_of(node.type).rank
        inputs = tuple(nodes[value] for value in node.inputs)
    else:
        # One contiguous source is the same program with one concat operand.
        axis, inputs = 0, (node,)
    operands = []
    for child in inputs:
        leaf = _strip_views(nodes, child)
        if leaf is None or leaf.op != "builtin.weight":
            return None
        key = str(leaf.attrs["key"])
        source = range_getter(key)
        if source is None:
            return None
        if source.nbytes != tensor_nbytes(tensor_of(child.type)):
            raise ArtifactError(f"Source byte count for {key!r} differs from its constant recipe.")
        operands.append({"key": key, "path": str(source.path), "offset": source.offset,
                         "nbytes": source.nbytes, "extent": _physical_byte_shape(child.type)[axis]})
    final_shape = [*buffer.shape,
                   *(buffer.dtype.lanes if isinstance(buffer.dtype, VectorType) else ()),
                   (buffer.dtype.elem_type if isinstance(buffer.dtype, VectorType) else buffer.dtype).itemsize]
    if prod(final_shape) != prod(shape):
        raise ArtifactError(f"Source layout for {buffer.id!r} changes its byte count.")
    return {"buffer": buffer.id, "shape": final_shape, "concat_shape": shape,
            "axis": axis, "operands": operands, "transforms": transforms}

def prepare_programs(
    module, checkpoint, buffers, destination, *, readonly_source=None, require_reflink=False, source_snapshot_dir=None,
):
    if readonly_source is not None:
        from flagmega.artifacts.materialized_source import prove_output_reuse
        proof = prove_output_reuse(module, readonly_source)
        programs = [
            {**p, "operands": [{**o, "path": str(readonly_source.path)} for o in p["operands"]]}
            for p in proof["programs"]
        ]
        return _snapshot_programs(programs, readonly_source, destination, require_reflink=True)
    if (not getattr(checkpoint, "supports_source_layout", True)
            or not callable(getattr(checkpoint, "source_file_digest", None))):
        return [], []
    getter = getattr(checkpoint, "tensor_byte_range", None)
    if getter is None:
        return [], []
    recipes = {output: recipe for recipe in module.constant_recipes for output in recipe.outputs}
    programs = []
    for buffer in buffers:
        recipe = recipes.get(buffer.weight_key)
        if recipe is None:
            continue
        program = build_program(buffer, recipe.node_map, buffer.weight_key, getter)
        if program is not None:
            programs.append(program)
    if getattr(checkpoint, "references_sources", False):
        return _reference_programs(programs, checkpoint)
    return _snapshot_programs(programs, checkpoint, destination, require_reflink=require_reflink,
                              source_snapshot_dir=source_snapshot_dir)

def _number_sources(programs, paths):
    source_indices = {path: index for index, path in enumerate(paths)}
    for program in programs:
        for operand in program["operands"]:
            operand["source"] = source_indices[operand.pop("path")]

def _reference_programs(programs, checkpoint):
    """Record the checkpoint files by absolute path and digest instead of snapshotting them into the artifact."""
    paths = sorted({operand["path"] for p in programs for operand in p["operands"]})
    sources = []
    for name in paths:
        source = Path(name).resolve()
        stat = source.stat()
        before = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        digest = checkpoint.source_file_digest(Path(name))
        stat = source.stat()
        if before != (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns):
            raise ArtifactError(f"Source {source} changed while recording its digest.")
        sources.append({"external": str(source), "nbytes": before[2], "sha256": digest})
    _number_sources(programs, paths)
    return programs, sources

def _snapshot_programs(programs, checkpoint, destination, *, require_reflink=False, source_snapshot_dir=None):
    paths = sorted({operand["path"] for p in programs for operand in p["operands"]})
    if not paths:
        return [], []
    from flagmega.artifacts.rdata import _clone_file
    def snapshot(item, staging):
        index, name = item
        source = Path(name)
        before = file_identity(source)
        digest = checkpoint.source_file_digest(source)
        relative = f"sources/{index:04d}.bin"
        target = destination / relative
        existing = file_identity(target) if not require_reflink and target.is_file() else None
        if (existing is not None and existing[2] == before[2]
                and verified_source_digest(target, digest, hash_file) == digest):
            snapshot, identity = target, existing
        else:
            snapshot = staging / target.name
            seed, seed_identity = source, before
            if not require_reflink and source_snapshot_dir is not None:
                candidate = source_snapshot_dir / relative
                if candidate.is_file():
                    existing = file_identity(candidate)
                    if existing[2] == before[2] and verified_source_digest(candidate, digest, hash_file) == digest:
                        seed, seed_identity = candidate, existing
            _clone_file(seed, snapshot, require_reflink=require_reflink)
            if file_identity(seed) != seed_identity:
                raise ArtifactError(f"Source {seed} changed while snapshotting readonly data.")
            identity = file_identity(snapshot)
        if file_identity(source) != before:
            raise ArtifactError(f"Source {source} changed while snapshotting readonly data.")
        return ({"path": relative, "nbytes": before[2], "sha256": digest}, snapshot, identity)

    with tempfile.TemporaryDirectory(prefix=".rdata-source-snapshots-", dir=destination) as temporary:
        staging = Path(temporary)
        with ThreadPoolExecutor(
            max_workers=min(32, len(paths)), thread_name_prefix="flagmega-source-snapshot"
        ) as workers:
            snapshots = list(workers.map(lambda item: snapshot(item, staging), enumerate(paths)))
        (destination / "sources").mkdir(exist_ok=True)
        sources = []
        for source, snapshot, identity in snapshots:
            path = destination / source["path"]
            if path != snapshot:
                os.replace(snapshot, path)
            relocated = file_identity(path)
            # Rename may change ctime, but cannot change the copied bytes.
            # Bind the copy proof to the final version only after checking the
            # same inode, size and data-modification time survived relocation.
            if (relocated != identity if snapshot == path else relocated[:4] != identity[:4]):
                raise ArtifactError(f"Readonly source snapshot changed while publishing: {path}.")
            remember_snapshot_digest(path, source["sha256"], relocated)
            sources.append(source)
    _number_sources(programs, paths)
    return programs, sources
