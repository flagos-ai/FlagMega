# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind Hexagon program records for the GGML provider ABI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from flagmega.compiler.core.codegen.cpp.platforms.hexagon.chunks import TABLE_MAGIC as CHUNK_TABLE_MAGIC
from flagmega.compiler.core.codegen.cpp.platforms.hexagon.chunks import chunks_of
from flagmega.export.ggml_weights import (
    GgufFile,
    coalesce_declared,
    declared_names,
    file_crc,
    name_entries,
    rdata_entries,
    rdata_identity,
    read_chunks,
    sample_crc,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--libs", type=Path, default=None)
    ap.add_argument("--kv-layout", default=None, choices=("llama", "paged"),
                    help="default: from the build (one KV block: llama); llama on a paged build declares sources "
                         "rewritten for llama.cpp's layout (FTT_KV_CELL_MAJOR)")
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--prefill-sizes", default="320,256,64,32,8,2")
    args = ap.parse_args(argv)
    gguf = GgufFile(args.gguf)
    sizes = [int(s) for s in args.prefill_sizes.split(",") if s]
    for part in range(args.parts):
        export_part(gguf, args.build, args.libs or args.build, part, sizes, args.kv_layout)


MANIFEST_VERSION = 2


def library_chunks(library):
    """Return the rdata chunk table compiled into the library (64-bit little-endian words:
    magic, n, lo/hi pairs, ~sum), or None for a library built without one. The runtime's library check reads
    the same table (flagmega_rt check_chunk_tables)."""
    data = Path(library).read_bytes()
    magic = CHUNK_TABLE_MAGIC.to_bytes(8, "little")
    tables, at = set(), data.find(magic)
    while at >= 0:
        def word(i, base=at):
            return int.from_bytes(data[base + 8 * i:base + 8 * i + 8], "little")
        n = word(1) if at + 24 <= len(data) else 0
        if 0 < n <= 4096 and (len(data) - at) // 8 >= 3 + 2 * n and \
                word(2 + 2 * n) == ~sum(word(i) for i in range(2 + 2 * n)) & (1 << 64) - 1:
            tables.add(tuple((word(2 + 2 * i), word(3 + 2 * i)) for i in range(n)))
        at = data.find(magic, at + 1)
    if len(tables) > 1:
        raise SystemExit(f"{library}: {len(tables)} different rdata chunk tables")
    return list(tables.pop()) if tables else None

def _tensor_raw_bytes(tensor) -> bytes:
    import torch

    contiguous = tensor.contiguous()
    return contiguous.view(torch.uint8).numpy().tobytes() if contiguous.numel() else b""

def program_args(artifact):
    """Launch arguments of an artifact in signature order: ``(name, kind, init_bytes_or_none, nbytes, role)``.

    Derived directly from the artifact's typed ``runtime_binding`` and verified buffer plan.
    """
    import torch

    from flagmega.abi.states.paged_attention import create_paged_attention_state
    from flagmega.artifacts import load_artifact
    from flagmega.ir import DistributedType, RefType, verify_buffer_plan
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    manifest, module = load_artifact(artifact, verify_rdata_payload=False)
    plan = verify_buffer_plan(module)
    binding = manifest["codegen"]["runtime_binding"]
    signature = list(binding["signature"])
    pools = {pool["name"]: pool for pool in binding["pools"]}
    arg_by_name = {arg["name"]: arg for arg in binding["arguments"]}
    tokens_per_call = int(module.metadata.get("tokens_per_call", 1))

    ref_cursors: dict[str, int] = {}
    paged_states: dict[str, dict[str, bytes]] = {}
    capacity, blocks = None, None
    args = []
    for index, name in enumerate(signature):
        if name in pools:
            args.append((name, f"pool.{pools[name]['storage']}", None, int(pools[name]["nbytes"]), "-"))
            continue
        arg = arg_by_name.get(name)
        if arg is None:
            raise SystemExit(f"{artifact}: signature argument {name!r} missing from runtime_binding")
        node_id = str(arg["value"])
        raw_type = module.node_map[node_id].type
        value_type = raw_type.tensor if isinstance(raw_type, DistributedType) else raw_type
        buf = plan.buffer_map[str(arg["buffer"])]
        nbytes = int(buf.nbytes)
        if arg["role"] == "result":
            args.append((name, "result", None, nbytes, "-"))
            continue
        if isinstance(value_type, RefType):
            field_idx = ref_cursors.get(node_id, 0)
            ref_cursors[node_id] = field_idx + 1
            field_name, _ = value_type.fields[field_idx]
            role = f"{value_type.name}.{field_name}"
            init = None
            if value_type.name == "paged_attention_kv_cache":
                if node_id not in paged_states:
                    config = paged_attention_state_config_from_type(value_type)
                    capacity = int(config.max_sequence_length)
                    blocks = int(config.num_blocks)
                    state = create_paged_attention_state(config)
                    paged_states[node_id] = {
                        fname: _tensor_raw_bytes(tensor) for fname, tensor in state.tensor_fields().items()
                    }
                raw = paged_states[node_id][field_name]
                nbytes = len(raw)
                init = raw if any(raw) else None
            args.append((name, "state", init, nbytes, role))
            continue
        kind = "input" if index == 0 else "param"
        init = None
        if name == "last_row":
            tensor = torch.full(
                tuple(d.fixed_value for d in value_type.shape),
                tokens_per_call - 1,
                dtype=getattr(torch, value_type.dtype.value),
            )
            raw = _tensor_raw_bytes(tensor)
            nbytes = len(raw)
            init = raw if any(raw) else None
        args.append((name, kind, init, nbytes, "-"))
    return manifest, tokens_per_call, args, (capacity, blocks)

def write_outputs(out, files):
    """Write each file to a .tmp and rename it over the old one, never in place: a build copied with hard links
    (cp -al) shares these inodes with the original."""
    for name, data in files.items():
        tmp = out / (name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(out / name)

def record_library(manifest, library):
    """Write the library's CRC-32 and size into a manifest exported before the library was built."""
    crc, size = file_crc(library)
    lines = [f"library {crc:08x} {size} {library.name}" if line.startswith("library ") else line
             for line in manifest.read_text().splitlines()]
    write_outputs(manifest.parent, {manifest.name: ("\n".join(lines) + "\n").encode()})

def _resolve_part_chunks(decode, library, chunks_path, named, total):
    recorded = Path(chunks_path) if chunks_path is not None else (library.parent / "chunks.txt")
    table = None if chunks_path is not None else library_chunks(library)
    if table is not None:
        chunks = table
        if (chunks[0][0] != 0 or chunks[-1][1] != total
                or any(a[1] != b[0] for a, b in zip(chunks, chunks[1:], strict=False))):
            raise SystemExit(f"{library}: its chunk table does not cover the {total}-byte rdata")
        if recorded.is_file() and read_chunks(recorded, total) != chunks:
            raise SystemExit(f"{recorded} differs from the chunk table compiled into {library}")
    elif recorded.is_file():
        chunks = read_chunks(recorded, total)
    else:
        print(f"{library.parent}: no chunks.txt beside the library: chunks computed from the weights' names (they "
              "must be the ones codegen.cpp.hexagon_chunks built the library with)", file=sys.stderr)
        chunks, _ = chunks_of(named)
    for lo, hi in chunks:
        for o, n, name in named:
            if name is not None and o < hi and o + n > lo and not (lo <= o and o + n <= hi):
                raise SystemExit(f"{decode}: weight {name} straddles rdata chunk [{lo}, {hi})")
    return chunks

def _collect_program_records(decode, artifacts):
    init = bytearray()
    records = []
    decode_manifest, decode_rdata, capacity, blocks = None, None, None, set()
    for program, (artifact, rows) in enumerate(artifacts):
        manifest, tokens, args, (cap, nblocks) = program_args(artifact)
        blocks.add(nblocks)
        if capacity is None:
            capacity = cap
        elif cap is not None and cap != capacity:
            raise SystemExit(f"{artifact}: KV capacity {cap}, {decode.name}'s {capacity}")
        if tokens != rows:
            raise SystemExit(f"{artifact}: {tokens} tokens per call, expected {rows}")
        if decode_manifest is None:
            decode_manifest, decode_rdata = manifest, rdata_identity(artifact, manifest)
        elif rdata_identity(artifact, manifest) != decode_rdata:
            raise SystemExit(f"{artifact}: its rdata differs from {decode.name}'s (programs of a part share one rdata)")
        records.append(f"program {program} {rows} {artifact.name}")
        artifact_meta = json.loads((artifact / "artifact.json").read_text())
        flags = artifact_meta.get("codegen", {}).get("hexagon_launch_flags") or []
        records.append("flags " + (",".join(flags) if flags else "-"))
        for name, kind, raw, nbytes, role in args:
            off = -1
            if raw is not None:
                off = len(init)
                init += raw
            records.append(f"arg {name} {kind} {nbytes} {off} {role}")
    return decode_manifest, capacity, blocks, init, records

def export_part(gguf, build, libdir, part, sizes, kv_layout, library_path=None, chunks_path=None,
                decode_name=None, prefill_names=None):
    decode = build / (decode_name or f"decode-s{part}")
    if prefill_names is not None:
        artifacts = [(decode, 1)] + [(build / name, n) for name, n in prefill_names]
    else:
        artifacts = [(decode, 1)] + [(build / f"prefill{n}-s{part}", n) for n in sizes]
    library = Path(library_path) if library_path is not None else (
        libdir / f"prefill{sizes[0]}-s{part}" / "libflagmega_programs.so" if sizes else
        libdir / f"decode-s{part}" / "libflagmega_programs.so"
    )
    entries, image, index = rdata_entries(decode)
    total = (max(o + n for o, n in entries) + 4095) & ~4095
    if "programs" in index:
        declared = declared_names(gguf, index, decode)
        named = coalesce_declared(gguf, entries, declared)
    else:
        print(f"{decode}: rdata index without source programs (v3): naming its entries by their bytes", file=sys.stderr)
        names = name_entries(gguf, entries, image)
        named = [(o, n, name) for (o, n), name in zip(entries, names, strict=True)]
    # The chunks are compiled into the library (flagmega.compiler.core.codegen.cpp.platforms.hexagon.chunks):
    # the table it carries is authoritative (the runtime refuses a manifest with other chunks), then the list it was
    # built with, chunks.txt beside it (libraries chunked before the table). Computing it again here only matches
    # when the weights are named exactly as hexagon_chunks named them.
    chunks = _resolve_part_chunks(decode, library, chunks_path, named, total)

    lines = [f"flagmega-ggml-manifest {MANIFEST_VERSION}"]
    derived = bytearray()
    decode_manifest, capacity, blocks, init, records = _collect_program_records(decode, artifacts)
    lines.append(f"target {decode_manifest['target']}")
    lines.append(f"artifact {decode_manifest.get('flagmega_artifact_version')} {decode_manifest.get('semantic_hash')}")
    # One KV block of the whole context is llama.cpp's KV layout ([layer][K/V][cell][kv head][dim]) as FlagMega
    # compiles it (build.py --kv-layout llama); a paged build is llama's only when its sources were rewritten for it
    # (FTT_KV_CELL_MAJOR), which only the caller knows.
    native = blocks == {1}
    if kv_layout is None:
        kv_layout = "llama" if native else "paged"
    elif kv_layout == "paged" and native:
        raise SystemExit(f"{decode}: one KV block of the whole context is the llama layout, not paged")
    elif kv_layout == "llama" and not native:
        print(f"{decode}: KV in {sorted(blocks)} blocks declared llama: the sources must have been rewritten for it",
              file=sys.stderr)
    lines.append(f"kv_layout {kv_layout}")
    arch = gguf.value("general.architecture")
    lines.append(f"block_count {gguf.value(f'{arch}.block_count')}")
    if capacity is None:
        raise SystemExit(f"{decode}: no paged attention state (KV capacity unknown)")
    lines.append(f"capacity {capacity}")
    # 0 bytes for a library that is still to be built: record_library fills it in.
    crc, size = (0, 0) if library_path is not None and not library.is_file() else file_crc(library)
    lines.append(f"library {crc:08x} {size} {library.name}")
    lines.append(f"rdata {total}")
    lines += [f"chunk {lo} {hi}" for lo, hi in chunks]
    with open(image, "rb") as f:
        for o, n, name in named:
            if name is None:
                f.seek(o)
                lines.append(f"derived {o} {n} {len(derived)}")
                derived += f.read(n)
            else:
                crc_val = sample_crc(lambda a, k, name=name: gguf.read(name, a, k), n)
                lines.append(f"weight {name} {o} {n} {crc_val:08x}")
    lines += records
    out = decode / "assets" / "ggml"
    out.mkdir(parents=True, exist_ok=True)
    write_outputs(out, {"init.bin": bytes(init), "derived.bin": bytes(derived),
                        "manifest.txt": ("\n".join(lines) + "\n").encode()})
    n_w = sum(1 for _, _, name in named if name is not None)
    print(f"{out}/manifest.txt: {len(artifacts)} programs, {n_w} weights, {len(named) - n_w} derived "
          f"({len(derived)} B), {len(chunks)} chunks, library {crc:08x}")
