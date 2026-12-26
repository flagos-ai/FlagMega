# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect and serialize pinned Triton GPU IR evidence."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.analyze.ttgir_parser import _TARGET_RE, _WARPS_RE, supports_ttgir, triton_target
from flagmega.errors import ArtifactError


@dataclass(frozen=True)
class TtgirDump:
    """One TTGIR file discovered in a Triton dump directory."""

    symbol: str
    source: str
    sha256: str
    target: str
    num_warps: int | None

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "source": self.source,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
        }


@dataclass(frozen=True)
class TtgirEntry:
    """One pinned specialization of one program entry."""

    symbol: str
    source: str
    sha256: str
    target: str
    num_warps: int | None
    primary: bool = False

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "source": self.source,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
            "primary": self.primary,
        }


@dataclass(frozen=True)
class TtgirEvidence:
    """Every program of one artifact with at least one collected dump."""

    artifact: str
    manifest_sha256: str
    target: str
    triton_target: str | None
    entries: tuple[TtgirEntry, ...]
    dump_dir: str = field(default="", repr=False, compare=False)

    def to_data(self) -> dict[str, Any]:
        from flagmega.analyze.ttgir import TTGIR_SCHEMA

        return {
            "schema": TTGIR_SCHEMA,
            "artifact": self.artifact,
            "manifest_sha256": self.manifest_sha256,
            "target": self.target,
            "triton_target": self.triton_target,
            "entries": [entry.to_data() for entry in self.entries],
        }


def _parse_dump(path: Path, dump_dir: Path) -> TtgirDump:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ArtifactError(f"Cannot read TTGIR dump {path}: {error}.") from error
    match = _TARGET_RE.search(text)
    if match is None:
        raise ArtifactError(f"{path} is not a Triton TTGIR dump: no ttg.target attribute.")
    warps = _WARPS_RE.search(text)
    return TtgirDump(
        symbol=path.stem,
        source=str(path.relative_to(dump_dir)),
        sha256=sha256(path.read_bytes()).hexdigest(),
        target=match.group(1),
        num_warps=None if warps is None else int(warps.group(1)),
    )


def collect_ttgir_dumps(dump_dir: str | Path) -> tuple[TtgirDump, ...]:
    """Discover every TTGIR file below ``dump_dir`` in a stable order."""

    root = Path(dump_dir).resolve()
    if not root.is_dir():
        raise ArtifactError(f"Triton dump directory is missing: {root}.")
    seen: dict[tuple[str, str], TtgirDump] = {}
    for path in root.rglob("*.ttgir"):
        dump = _parse_dump(path, root)
        seen.setdefault((dump.symbol, dump.sha256), dump)
    if not seen:
        raise ArtifactError(f"No TTGIR dumps were written below {root}.")
    return tuple(sorted(seen.values(), key=lambda dump: (dump.symbol, dump.sha256)))


def _program_symbols(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    codegen = manifest.get("codegen")
    if not isinstance(codegen, Mapping) and isinstance(manifest.get("buckets"), (list, tuple)):
        anchor_id = manifest.get("anchor_bucket_id")
        for bucket in manifest["buckets"]:
            if isinstance(bucket, Mapping) and bucket.get("id") == anchor_id:
                codegen = bucket.get("codegen")
                break
    if not isinstance(codegen, Mapping):
        return ()
    symbols: list[str] = []
    for record in codegen.get("kernels") or ():
        if isinstance(record, Mapping):
            symbol = record.get("entry_symbol") or record.get("symbol")
            if isinstance(symbol, str) and symbol:
                symbols.append(symbol)
    if not symbols:
        for record in codegen.get("program_sources") or ():
            if isinstance(record, Mapping):
                symbol = record.get("symbol")
                if isinstance(symbol, str) and symbol:
                    symbols.append(symbol)
    if not symbols and isinstance(codegen.get("symbol"), str):
        symbols.append(codegen["symbol"])
    return tuple(sorted(set(symbols)))


def _require_ttgir_target(target: str) -> None:
    if not supports_ttgir(target):
        raise ArtifactError(f"TTGIR evidence is unavailable for {target!r} (Triton NPU backend).")


def collect_ttgir_evidence(
    artifact: str | Path,
    dump_dir: str | Path,
    *,
    symbols: Sequence[str] = (),
) -> TtgirEvidence:
    """Match dumps to every program the artifact launches, or fail."""

    root = Path(artifact).resolve()
    manifest_path = root / "artifact.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"FlagMega artifact manifest is missing: {manifest_path}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "executable":
        raise ArtifactError("TTGIR evidence requires an executable artifact.")
    target = str(manifest.get("target", ""))
    _require_ttgir_target(target)
    expected = tuple(sorted(set(symbols) if symbols else _program_symbols(manifest)))
    if not expected:
        raise ArtifactError("Executable artifact records no program entry symbols to trace.")
    expected_target = triton_target(target)

    dumps = collect_ttgir_dumps(dump_dir)
    by_symbol: dict[str, list[TtgirDump]] = {}
    for dump in dumps:
        by_symbol.setdefault(dump.symbol, []).append(dump)

    missing = [symbol for symbol in expected if symbol not in by_symbol]
    if missing:
        raise ArtifactError(
            "TTGIR dumps are missing for program entries: " + ", ".join(missing)
            + ". Capture them with TRITON_KERNEL_DUMP=1 and TRITON_DUMP_DIR pointed at one directory."
        )

    entries: list[TtgirEntry] = []
    for symbol in expected:
        candidates = by_symbol[symbol]
        if expected_target is not None:
            mismatched = [dump for dump in candidates if dump.target != expected_target]
            if mismatched:
                raise ArtifactError(
                    f"TTGIR dump target {mismatched[0].target!r} for {symbol!r} does not match "
                    f"the artifact target {target!r} ({expected_target!r})."
                )
        primary = min(candidate.sha256 for candidate in candidates)
        for dump in sorted(candidates, key=lambda dump: dump.sha256):
            entries.append(
                TtgirEntry(
                    symbol=symbol,
                    source=dump.source,
                    sha256=dump.sha256,
                    target=dump.target,
                    num_warps=dump.num_warps,
                    primary=dump.sha256 == primary,
                )
            )
    return TtgirEvidence(
        artifact=str(root),
        manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
        target=target,
        triton_target=expected_target,
        entries=tuple(entries),
        dump_dir=str(Path(dump_dir).resolve()),
    )


def write_ttgir_evidence(
    evidence: TtgirEvidence,
    output: str | Path,
    *,
    dump_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Copy pinned TTGIR bytes into ``output`` and write their manifest."""

    source_root = Path(dump_dir if dump_dir is not None else evidence.dump_dir).resolve()
    destination = Path(output).resolve()
    payloads: list[tuple[TtgirEntry, bytes, str]] = []
    for entry in evidence.entries:
        try:
            raw = (source_root / entry.source).read_bytes()
        except OSError as error:
            raise ArtifactError(f"Cannot read TTGIR dump {entry.source}: {error}.") from error
        digest = sha256(raw).hexdigest()
        if digest != entry.sha256:
            raise ArtifactError(f"TTGIR dump {entry.source} changed after collection.")
        name = (f"{entry.symbol}.ttgir"
                if entry.primary else f"{entry.symbol}.{entry.sha256[:12]}.ttgir")
        payloads.append((entry, raw, name))

    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for entry, raw, name in payloads:
        (destination / name).write_bytes(raw)
        records.append({
            "symbol": entry.symbol,
            "kind": "ttgir",
            "path": name,
            "sha256": entry.sha256,
            "target": entry.target,
            "num_warps": entry.num_warps,
            "primary": entry.primary,
            "source": entry.source,
        })
    manifest = {
        **evidence.to_data(),
        "entries": records,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
