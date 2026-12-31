# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read GGUF storage ranges and verify provider weight identities."""

from __future__ import annotations

import bisect
import hashlib
import json
import struct
import zlib
from pathlib import Path

from flagmega.abi.package.readonly_contract import SOURCE_LAYOUT_DIGEST
from flagmega.artifacts.readonly import read_rdata_index
from flagmega.errors import ImporterError
from flagmega.io.checkpoint_storage import GgufStorage
from flagmega.io.file_integrity import hash_file

SAMPLE = 4096


class GgufFile:
    """GGUF metadata and raw tensor byte ranges backed by ``flagmega.io.checkpoint_storage.GgufStorage``."""

    def __init__(self, path):
        try:
            self.storage = GgufStorage(path)
        except ImporterError as error:
            if "optional 'gguf' package" in str(error):
                raise SystemExit("the export needs the 'gguf' package (llama.cpp's gguf-py)") from error
            raise SystemExit(str(error)) from error
        self.path = self.storage.path
        self.align = self.storage.alignment
        size = self.path.stat().st_size
        spans = {name: self.storage.raw_tensor_range(name) for name in self.storage.keys}
        starts = sorted(span.offset for span in spans.values()) + [size]
        self.tensors, self.nbytes = {}, {}
        for name, span in spans.items():
            off = span.offset
            self.tensors[name] = (off, next(s for s in starts if s > off) - off)
            self.nbytes[name] = span.nbytes

    def sha256(self):
        """The file's SHA-256 (cached and stat-validated by ``GgufStorage``)."""
        return self.storage.source_file_digest(self.path)

    def value(self, key, default=None):
        return self.storage.metadata(key, default)

    def read(self, name, off, n):
        return self.storage.read_raw_bytes(name, off, n)

def sample_crc(read, nbytes):
    k = min(SAMPLE, nbytes)
    crc = zlib.crc32(read(0, k))
    crc = zlib.crc32(read(nbytes - k, k), crc)
    return zlib.crc32(struct.pack("<Q", nbytes), crc) & 0xFFFFFFFF

def file_crc(path):
    crc, size = 0, 0
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            crc = zlib.crc32(block, crc)
            size += len(block)
    return crc & 0xFFFFFFFF, size

def rdata_entries(artifact):
    """(offset, nbytes) of the artifact's rdata entries, sorted; the image path; and the index."""
    index = read_rdata_index(Path(artifact) / "assets")
    entries = sorted((int(e["offset"]), int(e["nbytes"])) for e in index["entries"])
    return entries, Path(artifact) / "assets" / str(index.get("image", "rdata.bin")), index

_IMAGE_SHA = {}

def rdata_identity(artifact, manifest):
    """What the programs of a part must share: the rdata pool's bytes. A v3 index's digest is the image's; a v5
    index's digest also covers the compiler's buffer names, which differ between a part's programs, so its identity
    is the layout (entries, program destinations and source ranges) plus the image's own SHA-256 (derived bytes)."""
    if manifest["rdata"].get("digest_kind") != SOURCE_LAYOUT_DIGEST:
        return manifest["rdata"]["sha256"]
    index = read_rdata_index(Path(artifact) / "assets")
    image = Path(artifact) / "assets" / str(index.get("image", "rdata.bin"))
    st = image.stat()
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if key not in _IMAGE_SHA:
        _IMAGE_SHA[key] = hash_file(image)
    sources = index["sources"]
    entries = tuple(sorted((int(e["offset"]), int(e["nbytes"])) for e in index["entries"]))
    programs = tuple(sorted((tuple(tuple(r) for r in p.get("ranges", [])),
                             tuple((sources[o["source"]]["sha256"], int(o["offset"]), int(o["nbytes"]))
                                   for o in p["operands"]),
                             json.dumps(p["transforms"], sort_keys=True)) for p in index["programs"]))
    return entries, programs, _IMAGE_SHA[key]

def _is_identity_transforms(transforms, nbytes):
    for tr in transforms:
        shape = tr.get("shape") or []
        strides = tr.get("source_strides") or []
        if len(shape) != len(strides) or not shape:
            return False
        prod = 1
        for dim, st in zip(reversed(shape), reversed(strides), strict=True):
            if int(st) != prod:
                return False
            prod *= int(dim)
        if prod != nbytes:
            return False
    return True

def _validate_tensor_pieces(gguf, by_tensor, where):
    names = {}
    for name, pieces in by_tensor.items():
        total = gguf.nbytes[name]
        if len(pieces) > 1 and any(p[1] == total for p in pieces):
            raise SystemExit(f"{where}: GGUF tensor {name} declared for two rdata entries")
        pieces.sort(key=lambda p: p[0])
        g_cur, r_base = 0, pieces[0][2]
        for g_off, n, r_off, key in pieces:
            if g_off != g_cur:
                raise SystemExit(
                    f"{where}: rdata entry {key} is GGUF bytes [+{g_off}, +{n}) of {name}, not a whole tensor"
                )
            if r_off != r_base + g_cur:
                raise SystemExit(
                    f"{where}: GGUF tensor {name} slices are not contiguous in rdata "
                    f"(expected {r_base + g_cur}, got {r_off})"
                )
            g_cur += n
        if g_cur != total:
            raise SystemExit(
                f"{where}: rdata entry {pieces[0][3]} covers {g_cur} of {total} bytes of {name}, not a whole tensor"
            )
        names[r_base] = name
    return names

def declared_names(gguf, index, where):
    """rdata offset -> GGUF tensor name for every weight the index declares (v5 programs). Each GGUF tensor must be
    covered exactly once as one whole untransformed tensor (or a set of contiguous slices that partition both the GGUF
    tensor and rdata with no gap), so the provider places llama.cpp's tensor at that offset as is."""
    sources = index["sources"]
    intervals = sorted((off, off + gguf.nbytes[name], name) for name, (off, _) in gguf.tensors.items())
    starts = [x[0] for x in intervals]

    def find_tensor(off, nbytes):
        idx = bisect.bisect_right(starts, off) - 1
        if idx >= 0:
            t_lo, t_hi, t_name = intervals[idx]
            if t_lo <= off and off + nbytes <= t_hi:
                return t_name, t_lo
        return None, 0

    entries = {e["buffer"]: e for e in index["entries"]}
    if len(entries) != len(index["entries"]):
        raise SystemExit(f"{where}: an rdata buffer has two entries")

    by_tensor = {}
    for program in index["programs"]:
        entry = entries.get(program["buffer"])
        operands = program["operands"]
        transforms = program["transforms"]
        bad_transform = transforms and not _is_identity_transforms(transforms, int(entry["nbytes"]))
        if entry is None or len(operands) != 1 or bad_transform:
            raise SystemExit(f"{where}: rdata program for {program['buffer']} is not one untransformed source range")
        o = operands[0]
        if sources[o["source"]]["sha256"] != gguf.sha256():
            raise SystemExit(f"{where}: built from another GGUF (source sha256 {sources[o['source']]['sha256']}, "
                             f"{gguf.path} is {gguf.sha256()})")
        o_off, o_n = int(o["offset"]), int(o["nbytes"])
        r_off, r_n = int(entry["offset"]), int(entry["nbytes"])
        if r_n != o_n:
            raise SystemExit(f"{where}: rdata entry {entry['key']} is GGUF bytes [{o_off}, +{o_n}), "
                             "not a whole tensor")
        if [list(r) for r in program.get("ranges", [])] != [[r_off, r_n]]:
            raise SystemExit(f"{where}: rdata program for {entry['key']} does not write exactly its entry")
        name, t_lo = find_tensor(o_off, o_n)
        if name is None:
            raise SystemExit(f"{where}: rdata entry {entry['key']} is GGUF bytes [{o_off}, +{o_n}), "
                             "not a whole tensor")
        by_tensor.setdefault(name, []).append((o_off - t_lo, o_n, r_off, entry["key"]))

    return _validate_tensor_pieces(gguf, by_tensor, where)

def coalesce_declared(gguf, entries, declared):
    """Combine contiguous virtual-slice rdata entries belonging to the same declared GGUF tensor."""
    named = []
    i = 0
    while i < len(entries):
        o, n = entries[i]
        name = declared.get(o)
        if name is not None and gguf.nbytes[name] > n:
            want = gguf.nbytes[name]
            span = n
            j = i + 1
            while span < want and j < len(entries) and entries[j][0] == o + span:
                span += entries[j][1]
                j += 1
            if span != want:
                raise SystemExit(f"coalesced weight {name} at rdata {o}: expected {want} B, got {span} B")
            named.append((o, want, name))
            i = j
        else:
            named.append((o, n, name))
            i += 1
    return named

def name_entries(gguf, entries, image):
    """Each rdata entry's GGUF tensor (a tensor of that size, within the GGUF's alignment padding, whose bytes equal
    the entry's), else None (a derived constant)."""
    by_room = {}
    for name, (_, room) in gguf.tensors.items():
        by_room.setdefault(room, []).append(name)
    out = []
    with open(image, "rb") as f:
        for off, n in entries:
            f.seek(off)
            raw, found = None, None
            for room in range(n, n + gguf.align):
                for name in by_room.get(room, ()):
                    raw = raw if raw is not None else hashlib.sha256(f.read(n)).digest()
                    if hashlib.sha256(gguf.read(name, 0, n)).digest() == raw:
                        found = name
                        break
                if found:
                    break
            out.append(found)
    return out

def read_chunks(path, total):
    """A recorded chunk list (lines "lo hi"): contiguous from 0 to the padded rdata end (total)."""
    chunks = [tuple(int(v) for v in line.split()) for line in Path(path).read_text().splitlines() if line.strip()]
    if (not chunks or any(len(c) != 2 or c[0] > c[1] for c in chunks) or chunks[0][0] != 0
            or chunks[-1][1] != total or any(a[1] != b[0] for a, b in zip(chunks, chunks[1:], strict=False))):
        raise SystemExit(f"{path}: not contiguous chunks of the {total}-byte rdata")
    return chunks
