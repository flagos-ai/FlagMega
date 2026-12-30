# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Helpers for inspecting split Triton program_sources in tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


def program_source_paths(root: str | Path, package: dict | None = None) -> tuple[Path, ...]:
    """Return ordered split Triton program source files under ``root``."""
    base = Path(root)
    if package is not None and package.get("program_sources"):
        return tuple(base / record["source"] for record in package["program_sources"])
    manifest_path = base / "artifact.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        codegen = manifest.get("codegen")
        if isinstance(codegen, dict) and codegen.get("program_sources"):
            return tuple(base / record["source"] for record in codegen["program_sources"])
        program_sections = [
            base / section["path"]
            for section in manifest.get("sections", ())
            if isinstance(section, dict) and str(section.get("name", "")).startswith("codegen.program.")
        ]
        if program_sections:
            return tuple(program_sections)
    program_dir = base / "program_sources"
    if program_dir.is_dir():
        files = sorted(program_dir.glob("*.py"))
        if files:
            return tuple(files)
    raise FileNotFoundError(f"No split Triton program_sources found under {base}")


def read_program_sources(root: str | Path, package: dict | None = None) -> str:
    """Read and join all split Triton program source files under ``root``."""
    return "\n".join(path.read_text(encoding="utf-8") for path in program_source_paths(root, package))


def import_program_sources(root: str | Path, package: dict | None = None) -> SimpleNamespace:
    """Import all split Triton program source files under ``root`` into one namespace."""
    base = Path(root)
    entries: dict[str, object] = {}
    all_programs: list[object] = []
    aliases: dict[str, str] = {}
    if package is not None:
        aliases = dict(package.get("program_entry_aliases") or {})
        records = package.get("program_sources") or ()
    else:
        records = ()
    if records:
        items = [(base / rec["source"], rec["symbol"], tuple(rec["symbols"])) for rec in records]
    else:
        items = [(path, path.stem, (path.stem,)) for path in program_source_paths(base)]
    for idx, (path, symbol, symbols) in enumerate(items):
        spec = importlib.util.spec_from_file_location(f"_flagmega_program_test_{symbol}_{idx}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in symbols:
            if hasattr(module, name):
                entries[name] = getattr(module, name)
        for attr, value in vars(module).items():
            if attr == "FLAGMEGA_KERNEL_PROGRAMS" and isinstance(value, (list, tuple)):
                all_programs.extend(value)
            elif attr.startswith(("FLAGMEGA_", "_flagmega_grid_")) and attr not in entries:
                entries[attr] = value
            elif attr not in entries and not attr.startswith("__"):
                entries[attr] = value
    for alias, target in aliases.items():
        while target in aliases:
            target = aliases[target]
        if target in entries:
            entries[alias] = entries[target]
    if all_programs:
        entries["FLAGMEGA_KERNEL_PROGRAMS"] = all_programs
    return SimpleNamespace(**entries)
