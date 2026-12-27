# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from flagmega.errors import ArtifactError

FMSHARE_HEADER = "FMSHARE 1"
CHUNK_BYTES = 8 * 1024 * 1024

_EXPERT_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ffn_gate_exps.weight", "gate"),
    ("ffn_up_exps.weight", "up"),
    ("ffn_down_exps.weight", "down"),
)


@dataclass(frozen=True)
class PackResult:
    output: Path
    rdata_size: int
    rdata_sha256: str
    delta_size: int
    delta_sha256: str


@dataclass(frozen=True)
class _TensorEntry:
    name: str
    rdata_off: int
    nb1: int
    nb2: int
    nb3: int
    gguf_off: int
    gguf_nbytes: int


@dataclass(frozen=True)
class _ContiguousRegion:
    start: int
    end: int
    gguf_off: int


@dataclass(frozen=True)
class _TripletRegion:
    start: int
    end: int
    n_experts: int
    expert_stride: int
    n_rows: int
    row_bytes: int
    gate_exp_bytes: int
    down_exp_bytes: int
    gate_gguf_off: int
    up_gguf_off: int
    down_gguf_off: int


_Region = _ContiguousRegion | _TripletRegion


@dataclass(frozen=True)
class _ShareMap:
    rdata_size: int
    gguf_size: int
    regions: tuple[_Region, ...]
    duplicate_checks: tuple[tuple[_Region, _Region], ...]
    delta_size: int


def _validate_nonneg_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ArtifactError(f"invalid {label}: {value!r}")
    return value


def _validate_sha256(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ArtifactError(f"invalid expected_sha256: {value!r}")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ArtifactError(f"invalid expected_sha256: {value!r}") from exc
    if any(ch not in "0123456789abcdefABCDEF" for ch in value):
        raise ArtifactError(f"invalid expected_sha256: {value!r}")
    return value.lower()


def _parse_uint(token: str, *, positive: bool = False) -> int:
    if not token.isascii() or not token.isdigit():
        raise ArtifactError(f"invalid integer token: {token!r}")
    val = int(token)
    if positive and val <= 0:
        raise ArtifactError(f"expected positive integer, got {val}")
    return val


def _resolve_root(root: Path) -> Path:
    try:
        root_real = root.resolve(strict=True)
    except OSError as exc:
        raise ArtifactError(f"invalid root directory: {root}") from exc
    if not root_real.is_dir():
        raise ArtifactError(f"root is not a directory: {root}")
    return root_real


def _safe_read_path(root_real: Path, *parts: str) -> Path:
    cur = root_real
    for part in parts:
        if part in ("", ".", "..") or "/" in part or "\\" in part:
            raise ArtifactError(f"unsafe path component: {part!r}")
        cur = cur / part
    try:
        resolved = cur.resolve(strict=True)
    except OSError as exc:
        raise ArtifactError(f"missing required path: {cur}") from exc
    if not resolved.is_relative_to(root_real):
        raise ArtifactError(f"path escapes root: {cur}")
    if not resolved.is_file():
        raise ArtifactError(f"expected regular file: {cur}")
    return resolved


def _safe_rdata_path(root_real: Path) -> Path:
    assets_dir = root_real / "assets"
    if assets_dir.is_symlink():
        raise ArtifactError(f"symlink not allowed: {assets_dir}")
    if assets_dir.exists() and not assets_dir.is_dir():
        raise ArtifactError(f"assets path is not a directory: {assets_dir}")
    rdata_path = assets_dir / "rdata.bin"
    if rdata_path.is_symlink():
        raise ArtifactError(f"symlink not allowed: {rdata_path}")
    resolved = rdata_path.resolve(strict=False)
    if not resolved.is_relative_to(root_real):
        raise ArtifactError(f"path escapes root: {rdata_path}")
    return rdata_path


def _validate_gguf_file(gguf: Path, expected_size: int) -> Path:
    try:
        st = gguf.stat()
    except OSError as exc:
        raise ArtifactError(f"cannot stat gguf: {gguf}") from exc
    if not gguf.is_file():
        raise ArtifactError(f"gguf is not a regular file: {gguf}")
    if st.st_size != expected_size:
        raise ArtifactError(
            f"gguf size mismatch: got {st.st_size}, expected {expected_size}"
        )
    return gguf


def _validate_rdata_token(token: str) -> None:
    prefix = "@ROOT@/"
    if not token.startswith(prefix):
        raise ArtifactError(f"unsafe rdata path template: {token!r}")
    rel = token[len(prefix) :]
    parts = rel.split("/")
    if any(p in ("", ".", "..") or "\\" in p for p in parts):
        raise ArtifactError(f"unsafe rdata path template: {token!r}")
    if rel != "assets/rdata.bin":
        raise ArtifactError(f"unexpected rdata path template: {token!r}")


def _split_expert_name(name: str) -> tuple[str, str] | None:
    for suffix, role in _EXPERT_SUFFIXES:
        if name == suffix:
            return "", role
        dot_suffix = "." + suffix
        if name.endswith(dot_suffix):
            return name[: -len(dot_suffix)], role
    return None


def _build_contiguous(
    entry: _TensorEntry,
    rdata_size: int,
    gguf_size: int,
) -> _ContiguousRegion:
    if entry.nb3 != entry.gguf_nbytes:
        raise ArtifactError(f"non-contiguous ordinary tensor: {entry.name!r}")
    if entry.nb3 % entry.nb2 != 0 or entry.nb2 % entry.nb1 != 0:
        raise ArtifactError(f"inconsistent strides for tensor: {entry.name!r}")
    start = entry.rdata_off
    end = start + entry.gguf_nbytes
    if end > rdata_size:
        raise ArtifactError(f"tensor {entry.name!r} rdata range out of bounds")
    if entry.gguf_off + entry.gguf_nbytes > gguf_size:
        raise ArtifactError(f"tensor {entry.name!r} gguf range out of bounds")
    return _ContiguousRegion(start=start, end=end, gguf_off=entry.gguf_off)


def _build_triplet(
    prefix: str,
    roles: dict[str, _TensorEntry],
    rdata_size: int,
    gguf_size: int,
) -> _TripletRegion:
    if set(roles) != {"gate", "up", "down"}:
        missing = sorted({"gate", "up", "down"} - set(roles))
        raise ArtifactError(f"incomplete expert triplet {prefix!r}: missing {missing}")
    gate, up, down = roles["gate"], roles["up"], roles["down"]
    expert_stride = gate.nb2
    total_span = gate.nb3
    if up.nb2 != expert_stride or down.nb2 != expert_stride:
        raise ArtifactError(f"expert stride mismatch in triplet {prefix!r}")
    if up.nb3 != total_span or down.nb3 != total_span:
        raise ArtifactError(f"expert span mismatch in triplet {prefix!r}")
    if total_span % expert_stride != 0:
        raise ArtifactError(f"total span not divisible by expert stride in {prefix!r}")
    n_experts = total_span // expert_stride

    if (
        gate.gguf_nbytes % n_experts != 0
        or up.gguf_nbytes % n_experts != 0
        or down.gguf_nbytes % n_experts != 0
    ):
        raise ArtifactError(f"tensor size not divisible by expert count in {prefix!r}")
    gate_exp = gate.gguf_nbytes // n_experts
    up_exp = up.gguf_nbytes // n_experts
    down_exp = down.gguf_nbytes // n_experts
    if gate_exp != up_exp:
        raise ArtifactError(f"gate/up expert size mismatch in {prefix!r}")
    gu_bytes = gate_exp + up_exp
    if gu_bytes + down_exp != expert_stride:
        raise ArtifactError(f"triplet expert bytes do not fill stride in {prefix!r}")

    if gate.nb1 != up.nb1 or gate.nb1 % 2 != 0:
        raise ArtifactError(f"invalid gate/up row stride in {prefix!r}")
    row_bytes = gate.nb1 // 2
    if gate_exp % row_bytes != 0:
        raise ArtifactError(f"gate expert size not divisible by row bytes in {prefix!r}")
    n_rows = gate_exp // row_bytes
    if up.rdata_off != gate.rdata_off + row_bytes:
        raise ArtifactError(f"unexpected up rdata offset in {prefix!r}")
    if down.rdata_off != gate.rdata_off + gu_bytes:
        raise ArtifactError(f"unexpected down rdata offset in {prefix!r}")
    if down_exp % down.nb1 != 0:
        raise ArtifactError(f"down expert size not divisible by row stride in {prefix!r}")

    start = gate.rdata_off
    end = start + total_span
    if end > rdata_size:
        raise ArtifactError(f"triplet {prefix!r} rdata range out of bounds")
    for entry in (gate, up, down):
        if entry.gguf_off + entry.gguf_nbytes > gguf_size:
            raise ArtifactError(f"tensor {entry.name!r} gguf range out of bounds")

    return _TripletRegion(
        start=start,
        end=end,
        n_experts=n_experts,
        expert_stride=expert_stride,
        n_rows=n_rows,
        row_bytes=row_bytes,
        gate_exp_bytes=gate_exp,
        down_exp_bytes=down_exp,
        gate_gguf_off=gate.gguf_off,
        up_gguf_off=up.gguf_off,
        down_gguf_off=down.gguf_off,
    )


def _build_share_map_regions(
    path: Path,
    rdata_size: int | None,
    gguf_size: int | None,
    ordinary: list[_TensorEntry],
    triplets: dict[str, dict[str, _TensorEntry]],
) -> tuple[int, int, list[_Region], list[tuple[_Region, _Region]]]:
    if rdata_size is None or gguf_size is None:
        raise ArtifactError(f"share map missing rdata or gguf header: {path}")

    raw_regions: list[_Region] = [
        _build_contiguous(e, rdata_size, gguf_size) for e in ordinary
    ]
    for prefix, roles in triplets.items():
        raw_regions.append(_build_triplet(prefix, roles, rdata_size, gguf_size))

    raw_regions.sort(key=lambda r: (r.start, r.end))

    regions: list[_Region] = []
    duplicate_checks: list[tuple[_Region, _Region]] = []
    for region in raw_regions:
        if not regions:
            regions.append(region)
            continue
        prev = regions[-1]
        if region.start == prev.start and region.end == prev.end:
            if region != prev:
                duplicate_checks.append((prev, region))
            continue
        if region.start < prev.end:
            raise ArtifactError(
                f"overlapping rdata regions [{prev.start}, {prev.end}) "
                f"and [{region.start}, {region.end})"
            )
        regions.append(region)

    return rdata_size, gguf_size, regions, duplicate_checks


def _parse_share_map(path: Path) -> _ShareMap:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ArtifactError(f"cannot read share map {path}: {exc}") from exc

    non_empty = [line.strip() for line in lines if line.strip()]
    if not non_empty or non_empty[0] != FMSHARE_HEADER:
        raise ArtifactError(f"invalid share map header in {path}")

    rdata_size: int | None = None
    gguf_size: int | None = None
    ordinary: list[_TensorEntry] = []
    triplets: dict[str, dict[str, _TensorEntry]] = {}

    for line in non_empty[1:]:
        parts = line.split()
        kind = parts[0]
        if kind == "rdata":
            if len(parts) != 3 or rdata_size is not None:
                raise ArtifactError(f"invalid rdata line: {line!r}")
            _validate_rdata_token(parts[1])
            rdata_size = _parse_uint(parts[2])
        elif kind == "gguf":
            if len(parts) != 3 or gguf_size is not None:
                raise ArtifactError(f"invalid gguf line: {line!r}")
            if parts[1] != "@GGUF@":
                raise ArtifactError(f"unsafe gguf path template: {parts[1]!r}")
            gguf_size = _parse_uint(parts[2])
        elif kind == "tensor":
            if len(parts) != 8:
                raise ArtifactError(f"invalid tensor line: {line!r}")
            entry = _TensorEntry(
                name=parts[1],
                rdata_off=_parse_uint(parts[2]),
                nb1=_parse_uint(parts[3], positive=True),
                nb2=_parse_uint(parts[4], positive=True),
                nb3=_parse_uint(parts[5], positive=True),
                gguf_off=_parse_uint(parts[6]),
                gguf_nbytes=_parse_uint(parts[7], positive=True),
            )
            split = _split_expert_name(entry.name)
            if split is None:
                ordinary.append(entry)
            else:
                prefix, role = split
                group = triplets.setdefault(prefix, {})
                prev = group.get(role)
                if prev is not None and prev != entry:
                    raise ArtifactError(f"conflicting duplicate tensor {entry.name!r}")
                group[role] = entry
        elif kind == "private":
            if len(parts) != 4:
                raise ArtifactError(f"invalid private directive: {line!r}")
            _parse_uint(parts[2], positive=True)
        else:
            raise ArtifactError(f"unknown share map directive: {line!r}")

    rdata_size, gguf_size, regions, duplicate_checks = _build_share_map_regions(
        path, rdata_size, gguf_size, ordinary, triplets
    )

    covered = sum(r.end - r.start for r in regions)
    return _ShareMap(
        rdata_size=rdata_size,
        gguf_size=gguf_size,
        regions=tuple(regions),
        duplicate_checks=tuple(duplicate_checks),
        delta_size=rdata_size - covered,
    )


def _read_exact(fp: BinaryIO, n: int, label: str) -> bytes:
    if n == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        data = fp.read(remaining)
        if not data:
            raise ArtifactError(f"unexpected EOF while reading {label}")
        chunks.append(data)
        remaining -= len(data)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _read_exact_at(fp: BinaryIO, offset: int, n: int, label: str) -> bytes:
    fp.seek(offset)
    return _read_exact(fp, n, label)


def _iter_stream_file(
    fp: BinaryIO, n: int, label: str, chunk_bytes: int
) -> Iterator[bytes]:
    remaining = n
    while remaining > 0:
        step = min(remaining, chunk_bytes)
        yield _read_exact(fp, step, label)
        remaining -= step


def _iter_region_chunks(
    region: _Region,
    gguf_fp: BinaryIO,
    chunk_bytes: int,
) -> Iterator[memoryview | bytes]:
    if isinstance(region, _ContiguousRegion):
        gguf_fp.seek(region.gguf_off)
        yield from _iter_stream_file(
            gguf_fp, region.end - region.start, "gguf", chunk_bytes
        )
        return

    gu_bytes = region.gate_exp_bytes * 2
    if region.expert_stride <= chunk_bytes:
        batch = max(1, min(region.n_experts, chunk_bytes // region.expert_stride))
        for e0 in range(0, region.n_experts, batch):
            k = min(batch, region.n_experts - e0)
            gate_raw = _read_exact_at(
                gguf_fp,
                region.gate_gguf_off + e0 * region.gate_exp_bytes,
                k * region.gate_exp_bytes,
                "gguf",
            )
            up_raw = _read_exact_at(
                gguf_fp,
                region.up_gguf_off + e0 * region.gate_exp_bytes,
                k * region.gate_exp_bytes,
                "gguf",
            )
            down_raw = _read_exact_at(
                gguf_fp,
                region.down_gguf_off + e0 * region.down_exp_bytes,
                k * region.down_exp_bytes,
                "gguf",
            )
            out = np.empty((k, region.expert_stride), dtype=np.uint8)
            gate_arr = np.frombuffer(gate_raw, dtype=np.uint8).reshape(
                k, region.n_rows, region.row_bytes
            )
            up_arr = np.frombuffer(up_raw, dtype=np.uint8).reshape(
                k, region.n_rows, region.row_bytes
            )
            down_arr = np.frombuffer(down_raw, dtype=np.uint8).reshape(
                k, region.down_exp_bytes
            )
            for i in range(k):
                gu_view = out[i, :gu_bytes].reshape(
                    region.n_rows, 2, region.row_bytes
                )
                gu_view[:, 0, :] = gate_arr[i]
                gu_view[:, 1, :] = up_arr[i]
            out[:, gu_bytes:] = down_arr
            yield memoryview(out).cast("B")
        return

    rows_per_chunk = max(1, chunk_bytes // (2 * region.row_bytes))
    for e in range(region.n_experts):
        gate_base = region.gate_gguf_off + e * region.gate_exp_bytes
        up_base = region.up_gguf_off + e * region.gate_exp_bytes
        for r0 in range(0, region.n_rows, rows_per_chunk):
            nr = min(rows_per_chunk, region.n_rows - r0)
            nbytes = nr * region.row_bytes
            gate_raw = _read_exact_at(
                gguf_fp, gate_base + r0 * region.row_bytes, nbytes, "gguf"
            )
            up_raw = _read_exact_at(
                gguf_fp, up_base + r0 * region.row_bytes, nbytes, "gguf"
            )
            buf = np.empty((nr, 2, region.row_bytes), dtype=np.uint8)
            buf[:, 0, :] = np.frombuffer(gate_raw, dtype=np.uint8).reshape(
                nr, region.row_bytes
            )
            buf[:, 1, :] = np.frombuffer(up_raw, dtype=np.uint8).reshape(
                nr, region.row_bytes
            )
            yield memoryview(buf).cast("B")
        gguf_fp.seek(region.down_gguf_off + e * region.down_exp_bytes)
        yield from _iter_stream_file(
            gguf_fp, region.down_exp_bytes, "gguf", chunk_bytes
        )


def _assert_streams_equal(
    it_a: Iterator[memoryview | bytes],
    it_b: Iterator[memoryview | bytes],
) -> None:
    buf_a = b""
    buf_b = b""
    off_a = 0
    off_b = 0
    while True:
        while off_a == len(buf_a):
            chunk = next(it_a, None)
            if chunk is None:
                break
            buf_a = bytes(chunk)
            off_a = 0
        while off_b == len(buf_b):
            chunk = next(it_b, None)
            if chunk is None:
                break
            buf_b = bytes(chunk)
            off_b = 0
        rem_a = len(buf_a) - off_a
        rem_b = len(buf_b) - off_b
        if rem_a == 0 and rem_b == 0:
            return
        if rem_a == 0 or rem_b == 0:
            raise ArtifactError("conflicting duplicate rdata mapping")
        n = min(rem_a, rem_b)
        if memoryview(buf_a)[off_a : off_a + n] != memoryview(buf_b)[off_b : off_b + n]:
            raise ArtifactError("conflicting duplicate rdata mapping")
        off_a += n
        off_b += n


def _verify_duplicate_regions(
    checks: tuple[tuple[_Region, _Region], ...],
    gguf_path: Path,
    chunk_bytes: int,
) -> None:
    if not checks:
        return
    with gguf_path.open("rb") as fp_a, gguf_path.open("rb") as fp_b:
        for reg_a, reg_b in checks:
            _assert_streams_equal(
                _iter_region_chunks(reg_a, fp_a, chunk_bytes),
                _iter_region_chunks(reg_b, fp_b, chunk_bytes),
            )


def _iter_reconstructed(
    share_map: _ShareMap,
    gguf_fp: BinaryIO,
    delta_fp: BinaryIO,
    chunk_bytes: int,
) -> Iterator[memoryview | bytes]:
    cursor = 0
    for region in share_map.regions:
        if region.start > cursor:
            yield from _iter_stream_file(
                delta_fp, region.start - cursor, "rdata.delta", chunk_bytes
            )
        yield from _iter_region_chunks(region, gguf_fp, chunk_bytes)
        cursor = region.end
    if cursor < share_map.rdata_size:
        yield from _iter_stream_file(
            delta_fp, share_map.rdata_size - cursor, "rdata.delta", chunk_bytes
        )


def _resolve_pack_paths(
    root_real: Path,
    gguf: Path,
    output: Path,
    share_map_path: Path,
    share_map: _ShareMap,
) -> tuple[Path, Path, Path]:
    rdata_path = _safe_rdata_path(root_real)
    if not rdata_path.exists() or not rdata_path.is_file():
        raise ArtifactError(f"missing rdata.bin: {rdata_path}")
    try:
        rdata_actual_size = rdata_path.stat().st_size
    except OSError as exc:
        raise ArtifactError(f"cannot stat rdata.bin: {rdata_path}") from exc
    if rdata_actual_size != share_map.rdata_size:
        raise ArtifactError(
            f"rdata.bin size mismatch: got {rdata_actual_size}, expected {share_map.rdata_size}"
        )

    gguf_path = _validate_gguf_file(Path(gguf), share_map.gguf_size)

    output_path = Path(output)
    if output_path.is_symlink():
        raise ArtifactError(f"output must not be a symlink: {output_path}")
    if output_path.exists() and output_path.is_dir():
        raise ArtifactError(f"output is a directory: {output_path}")
    output_resolved = output_path.resolve(strict=False)
    for src in (rdata_path.resolve(), gguf_path.resolve(), share_map_path.resolve()):
        if output_resolved == src:
            raise ArtifactError(f"output collides with input file: {output_path}")

    return rdata_path, gguf_path, output_path


def pack(root: Path, gguf: Path, output: Path) -> PackResult:
    root_real = _resolve_root(Path(root))
    chunk_bytes = CHUNK_BYTES
    share_map_path = _safe_read_path(root_real, "assets", "arm", "share.map.in")
    share_map = _parse_share_map(share_map_path)

    rdata_path, gguf_path, output_path = _resolve_pack_paths(
        root_real, gguf, output, share_map_path, share_map
    )

    _verify_duplicate_regions(share_map.duplicate_checks, gguf_path, chunk_bytes)

    tmp_path: Path | None = None
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".rdata.delta.tmp.", dir=output_path.parent
        )
        tmp_path = Path(tmp_name)

        delta_hasher = hashlib.sha256()
        delta_written = 0
        with rdata_path.open("rb") as rdata_fp, os.fdopen(fd, "wb") as delta_out:
            cursor = 0
            for region in share_map.regions:
                if region.start > cursor:
                    rdata_fp.seek(cursor)
                    for chunk in _iter_stream_file(
                        rdata_fp, region.start - cursor, "rdata.bin", chunk_bytes
                    ):
                        delta_out.write(chunk)
                        delta_hasher.update(chunk)
                        delta_written += len(chunk)
                cursor = region.end
            if cursor < share_map.rdata_size:
                rdata_fp.seek(cursor)
                for chunk in _iter_stream_file(
                    rdata_fp, share_map.rdata_size - cursor, "rdata.bin", chunk_bytes
                ):
                    delta_out.write(chunk)
                    delta_hasher.update(chunk)
                    delta_written += len(chunk)
            delta_out.flush()
            os.fsync(delta_out.fileno())

        if delta_written != share_map.delta_size:
            raise ArtifactError(
                f"delta size mismatch: wrote {delta_written}, expected {share_map.delta_size}"
            )

        rdata_hasher = hashlib.sha256()
        verified = 0
        with (
            rdata_path.open("rb") as rdata_fp,
            gguf_path.open("rb") as gguf_fp,
            tmp_path.open("rb") as delta_fp,
        ):
            for chunk in _iter_reconstructed(share_map, gguf_fp, delta_fp, chunk_bytes):
                chunk_mv = memoryview(chunk).cast("B")
                ref = _read_exact(rdata_fp, len(chunk_mv), "rdata.bin")
                if chunk_mv != memoryview(ref):
                    raise ArtifactError(
                        f"reconstructed byte mismatch at rdata offset {verified}"
                    )
                rdata_hasher.update(chunk_mv)
                verified += len(chunk_mv)
            if verified != share_map.rdata_size:
                raise ArtifactError(
                    f"reconstructed size mismatch: got {verified}, expected {share_map.rdata_size}"
                )
            if rdata_fp.read(1):
                raise ArtifactError("rdata.bin has trailing unread bytes")
            if delta_fp.read(1):
                raise ArtifactError("rdata.delta has trailing unread bytes")

        os.replace(tmp_path, output_path)
        tmp_path = None
        return PackResult(
            output=output_path,
            rdata_size=share_map.rdata_size,
            rdata_sha256=rdata_hasher.hexdigest(),
            delta_size=delta_written,
            delta_sha256=delta_hasher.hexdigest(),
        )
    except ArtifactError:
        raise
    except OSError as exc:
        raise ArtifactError(f"pack I/O error: {exc}") from exc
    finally:
        if tmp_path is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_path)


def restore(root: Path, gguf: Path, expected_size: int, expected_sha256: str) -> Path:
    root_real = _resolve_root(Path(root))
    _validate_nonneg_int(expected_size, "expected_size")
    expected_hex = _validate_sha256(expected_sha256)
    chunk_bytes = CHUNK_BYTES

    rdata_path = _safe_rdata_path(root_real)
    if rdata_path.exists():
        if not rdata_path.is_file():
            raise ArtifactError(
                f"rdata.bin exists and is not a regular file: {rdata_path}"
            )
        return rdata_path

    share_map_path = _safe_read_path(root_real, "assets", "arm", "share.map.in")
    delta_path = _safe_read_path(root_real, "assets", "host_tables", "rdata.delta")
    share_map = _parse_share_map(share_map_path)

    if share_map.rdata_size != expected_size:
        raise ArtifactError(
            f"expected_size mismatch: got {expected_size}, map expects {share_map.rdata_size}"
        )

    gguf_path = _validate_gguf_file(Path(gguf), share_map.gguf_size)

    try:
        delta_actual_size = delta_path.stat().st_size
    except OSError as exc:
        raise ArtifactError(f"cannot stat rdata.delta: {delta_path}") from exc
    if delta_actual_size != share_map.delta_size:
        raise ArtifactError(
            f"rdata.delta size mismatch: got {delta_actual_size}, expected {share_map.delta_size}"
        )

    _verify_duplicate_regions(share_map.duplicate_checks, gguf_path, chunk_bytes)

    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".rdata.bin.tmp.", dir=rdata_path.parent
        )
        tmp_path = Path(tmp_name)

        hasher = hashlib.sha256()
        written = 0
        with (
            gguf_path.open("rb") as gguf_fp,
            delta_path.open("rb") as delta_fp,
            os.fdopen(fd, "wb") as out_fp,
        ):
            for chunk in _iter_reconstructed(share_map, gguf_fp, delta_fp, chunk_bytes):
                chunk_mv = memoryview(chunk).cast("B")
                out_fp.write(chunk_mv)
                hasher.update(chunk_mv)
                written += len(chunk_mv)
            if delta_fp.read(1):
                raise ArtifactError("rdata.delta has trailing unread bytes")
            out_fp.flush()
            os.fsync(out_fp.fileno())

        if written != expected_size:
            raise ArtifactError(
                f"restored size mismatch: got {written}, expected {expected_size}"
            )
        actual_hex = hasher.hexdigest()
        if actual_hex != expected_hex:
            raise ArtifactError(
                f"restored sha256 mismatch: got {actual_hex}, expected {expected_hex}"
            )

        try:
            os.link(tmp_path, rdata_path)
        except FileExistsError as exc:
            if rdata_path.is_symlink() or not rdata_path.is_file():
                raise ArtifactError(
                    f"existing rdata.bin is not a regular file: {rdata_path}"
                ) from exc
        return rdata_path
    except ArtifactError:
        raise
    except OSError as exc:
        raise ArtifactError(f"restore I/O error: {exc}") from exc
    finally:
        if tmp_path is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_path)
