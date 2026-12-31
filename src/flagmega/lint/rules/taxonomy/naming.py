# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Taxonomy naming and vocabulary rules."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding
from flagmega.lint.core.vocab import ALLOWED_VENDORS, DEPRECATED_PLATFORM_TOKENS, TRANSFORM_VERBS

PLATFORM_VOCAB = "taxonomy/platform-vocab"
NO_REDUNDANT_AFFIX = "taxonomy/no-redundant-affix"
DTYPE_VOCAB = "taxonomy/dtype-vocab"
TRANSFORM_VERB_PREFIX = "taxonomy/transform-verb-prefix"

_PLATFORM_CONTAINERS = {
    ("compiler", "targets"): frozenset({"ftt"}),
    ("runtime", "hal"): frozenset({"host"}),
    ("runtime", "backends", "triton", "kernels"): frozenset({"portable"}),
    ("compiler", "core", "dialects", "hardware"): frozenset(),
    ("compiler", "core", "codegen", "cpp", "ftt", "include", "ftt", "arch"): frozenset(),
}
_ROLE_SUFFIXES = {
    "bindings": ("_renderer", "_renderers", "_implementations"),
    "providers": ("_provider", "_providers"),
    "catalogs": ("_implementations", "_model", "_models"),
}
_PASS_BASES = frozenset({
    Path("compiler/core/passes/core/function_pass.py"), Path("compiler/core/passes/core/prim_function_pass.py"),
})
_RUNTIME_KERNELS = Path("runtime/backends/triton/kernels")
_FROZEN_IQ4_Q8_KERNEL_FAMILIES = frozenset({"iq4_q8_glu", "iq4_q8_interleaved", "iq4_q8_projection"})
_QUANTIZED_KERNELS = ("compiler", "core", "codegen", "triton", "kernels", "quantized")


def _path_finding(rule: str, path: Path, message: str) -> Finding:
    return Finding(rule, (SOURCE_DIRECTORY / path).as_posix(), 1, message)


def stem_of(path: Path) -> str:
    if path.name.endswith((".py.jinja", ".cpp.jinja")):
        return Path(path.stem).stem
    return path.stem


def tokens_of(name: str) -> set[str]:
    pieces = name.split("_")
    return set(pieces) | {f"{left}_{right}" for left, right in pairwise(pieces)}


def _platform_containers(parts: tuple[str, ...]) -> Iterator[tuple[int, frozenset[str]]]:
    for prefix, exemptions in _PLATFORM_CONTAINERS.items():
        if parts[:len(prefix)] == prefix:
            yield len(prefix), exemptions
    for index, name in enumerate(parts):
        if name == "platforms":
            yield index + 1, frozenset()


def _platform_directory_findings(parts: tuple[str, ...]) -> Iterator[Finding]:
    for start, exemptions in _platform_containers(parts):
        if start >= len(parts):
            continue
        vendor = parts[start]
        if vendor in exemptions:
            continue
        if vendor not in ALLOWED_VENDORS:
            yield _path_finding(PLATFORM_VOCAB, Path(*parts[:start + 1]), f"Unknown platform vendor {vendor!r}")
        elif start + 1 < len(parts):
            arch = parts[start + 1]
            if arch != "passes" and arch not in ALLOWED_VENDORS[vendor]:
                yield _path_finding(
                    PLATFORM_VOCAB, Path(*parts[:start + 2]), f"Unknown architecture {arch!r} for {vendor!r}",
                )


def check_platform_vocab(paths: tuple[Path, ...]) -> Iterator[Finding]:
    directories: set[tuple[str, ...]] = set()
    for path in paths:
        parts = path.parts[:-1]
        deprecated = DEPRECATED_PLATFORM_TOKENS.intersection(
            token for name in (*parts, stem_of(path)) for token in tokens_of(name)
        )
        if deprecated:
            vocabulary = ", ".join(sorted(deprecated))
            yield _path_finding(PLATFORM_VOCAB, path, f"Deprecated platform vocabulary: {vocabulary}")
        directories.add(parts)
    for parts in sorted(directories):
        yield from _platform_directory_findings(parts)


def _platform_affix(parts: tuple[str, ...], stem: str) -> bool:
    if len(parts) < 2:
        return False
    vendor, arch = parts[-2:]
    if vendor not in ALLOWED_VENDORS or arch not in ALLOWED_VENDORS[vendor]:
        return False
    return (
        stem.startswith((f"{vendor}_", f"{arch}_"))
        or stem.endswith((f"_{vendor}", f"_{arch}"))
        or f"_{arch}_" in stem
    )


def _has_redundant_affix(path: Path, stem: str) -> bool:
    parts = path.parts[:-1]
    return (
        any(role in parts and stem.endswith(suffixes) for role, suffixes in _ROLE_SUFFIXES.items())
        or ("providers" in parts and stem.startswith("_providers_"))
        or ("passes" in parts and path not in _PASS_BASES and stem.endswith("_pass"))
        or (path.is_relative_to(_RUNTIME_KERNELS) and stem.endswith(("_kernel", "_kernels")))
        or _platform_affix(parts, stem.lstrip("_"))
    )


def check_no_redundant_affix(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        if (path.suffix in {".py", ".jinja"} and path.name != "__init__.py"
                and _has_redundant_affix(path, stem_of(path))):
            yield _path_finding(NO_REDUNDANT_AFFIX, path, f"File name has a redundant affix: {path.name}")


def check_dtype_vocab(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        parts = path.parts
        quantized = len(parts) > 7 and parts[:6] == _QUANTIZED_KERNELS
        family = parts[6] if quantized else ""
        directories = parts[:-1]
        frozen = family in _FROZEN_IQ4_Q8_KERNEL_FAMILIES
        if frozen:
            directories = parts[7:-1]
        if any("iq4_q8" in name for name in directories) or (
            "iq4_q8" in path.name and not (frozen and path.suffix == ".jinja")
        ):
            yield _path_finding(DTYPE_VOCAB, path, "Use iq4_xs_q8_1 in place of iq4_q8")
        if path.suffix != ".jinja":
            continue
        forbidden: tuple[str, ...] = ()
        if family in {"block_fp8", "gated_block_fp8"}:
            forbidden = ("iq4", "q4_0", "q5_k", "q6_k", "nvfp4", "gguf")
        elif family.startswith("nvfp4_"):
            forbidden = ("fp8", "iq4", "q4_0", "q5_k", "q6_k")
        if any(token in path.name for token in forbidden):
            yield _path_finding(DTYPE_VOCAB, path, f"Template mixes formats in kernel family {family!r}")


def _is_transform(parts: tuple[str, ...]) -> bool:
    if parts[:1] != ("compiler",):
        return False
    sub = parts[1:]
    if sub[:1] == ("core",):
        core_sub = sub[1:]
        return (
            (len(core_sub) == 3 and core_sub[:2] == ("passes", "functions"))
            or (len(core_sub) == 3 and core_sub[:2] == ("rewrite", "algebraic"))
            or (len(core_sub) == 4 and (
                core_sub[:3] == ("dialects", "ftt", "rules")
                or (core_sub[:2] == ("passes", "tir") and core_sub[2] in {"fusion", "lowering"})
            ))
        )
    return (
        (len(sub) == 3 and sub[0] == "ops" and (
            sub[1] == "fused"
            or (
                not sub[2].startswith(("evaluate", "distribute"))
                and sub[2] not in {"qkv_head.py", "gated_delta_core.py"}
            )
        ))
        or (len(sub) == 5 and sub[0] == "targets" and sub[1] in ALLOWED_VENDORS
            and sub[2] in ALLOWED_VENDORS[sub[1]] and sub[3] == "passes")
    )


def check_transform_verb_prefix(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        if path.suffix != ".py" or path.name == "__init__.py" or not _is_transform(path.parts):
            continue
        if path.stem.endswith(("_analysis", "_cost", "_verifier")) or path.stem.split("_", 1)[0] in TRANSFORM_VERBS:
            continue
        yield _path_finding(TRANSFORM_VERB_PREFIX, path, "Transform module name must start with an imperative verb")


def run_platform_vocab(ctx: LintContext) -> Iterator[Finding]:
    yield from check_platform_vocab(ctx.paths)


def run_no_redundant_affix(ctx: LintContext) -> Iterator[Finding]:
    yield from check_no_redundant_affix(ctx.paths)


def run_dtype_vocab(ctx: LintContext) -> Iterator[Finding]:
    yield from check_dtype_vocab(ctx.paths)


def run_transform_verb_prefix(ctx: LintContext) -> Iterator[Finding]:
    yield from check_transform_verb_prefix(ctx.paths)


__all__ = [
    "DTYPE_VOCAB",
    "NO_REDUNDANT_AFFIX",
    "PLATFORM_VOCAB",
    "TRANSFORM_VERB_PREFIX",
    "check_dtype_vocab",
    "check_no_redundant_affix",
    "check_platform_vocab",
    "check_transform_verb_prefix",
    "run_dtype_vocab",
    "run_no_redundant_affix",
    "run_platform_vocab",
    "run_transform_verb_prefix",
    "stem_of",
    "tokens_of",
]
