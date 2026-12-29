# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fingerprint a shared JIT entry and its compiler-owned source dependencies."""

import ast
import hashlib
from pathlib import Path

_ROOT = Path(__file__).parent
_PREFIX = "flagmega.compiler.core.codegen.triton.kernels._shared.jit."


def jit_source_digest(source: Path) -> str:
    entries = {}
    pending = [source]
    while pending:
        path = pending.pop()
        name = path.relative_to(_ROOT).as_posix()
        if name in entries:
            continue
        raw = path.read_bytes()
        entries[name] = hashlib.sha256(raw).digest()
        for node in ast.walk(ast.parse(raw, filename=str(path))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(_PREFIX):
                relative = Path(*node.module.removeprefix(_PREFIX).split("."))
                pending.append((_ROOT / relative).with_suffix(".py"))
    digest = hashlib.sha256()
    for name, content in sorted(entries.items()):
        digest.update(name.encode("utf-8") + b"\0" + content)
    return digest.hexdigest()
