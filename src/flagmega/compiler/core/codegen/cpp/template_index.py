# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Variant names that dispatch into a shared C++ template body."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemplateAlias:
    body: str
    family: str
    variant: str
    platform: str
    options: tuple[tuple[str, str], ...]
    guarded: bool

    def source(self) -> str:
        text = [f"// flagmega-kernel: {self.family}/{self.variant} platform={self.platform}"]
        text.extend(f"{{% set {name} = {value} %}}" for name, value in self.options)
        if self.guarded:
            text.append("{% if render_calls is defined %}")
        text.append(f'{{% include "{self.body}" %}}')
        if self.guarded:
            text.append("{% endif %}")
        return "\n".join((*text, ""))


def _variants(directory: str, body: str, names: str, *, variant_option: str = "",
              options: tuple[tuple[str, str], ...] = (), guarded: bool = True) -> dict[str, TemplateAlias]:
    parts = directory.split("/")
    family = parts[1]
    platform = parts[3] if len(parts) > 3 else "generic"
    result = {}
    for variant in names.split():
        parameters = (*options, (variant_option, f'"{variant}"')) if variant_option else options
        result[f"kernels/{directory}/{variant}.cpp.jinja"] = TemplateAlias(
            body, family, variant, platform, parameters, guarded,
        )
    return result


@dataclass(frozen=True)
class HeaderCallAlias:
    """Thin C++ wrapper template delegating directly to a header-only op template."""

    family: str
    variant: str
    platform: str
    headers: tuple[str, ...]
    body_lines: tuple[str, ...]
    include_common: bool = True

    def source(self) -> str:
        lines: list[str] = []
        if self.include_common:
            lines.append('{% import "entrypoints/_common.cpp.jinja" as entry with context %}')
        platform_suffix = f" platform={self.platform}" if self.platform != "generic" else ""
        lines.append(f"// flagmega-kernel: {self.family}/{self.variant}{platform_suffix}")
        lines.extend(f"#include <{header}>" for header in self.headers)
        lines.append(
            f'{{% for call in render_calls if call.family == "{self.family}" '
            f'and call.variant == "{self.variant}" %}}'
        )
        lines.append("static FTT_DEVICE void {{ call.symbol }}({{ entry.device_signature(call) }}) {")
        lines.extend(self.body_lines)
        lines.append("}")
        lines.append("{% endfor %}")
        return "\n".join((*lines, ""))


TEMPLATE_ALIASES: dict[str, TemplateAlias | HeaderCallAlias] = {}


def register_cpp_header_call(
    directory: str,
    variant: str,
    *,
    headers: tuple[str, ...],
    body_lines: tuple[str, ...],
    include_common: bool = True,
) -> None:
    """Register a thin C++ header-only template call wrapper from an op codegen slice."""
    parts = directory.split("/")
    family = parts[1]
    platform = parts[3] if len(parts) > 3 else "generic"
    path = f"kernels/{directory}/{variant}.cpp.jinja"
    alias = HeaderCallAlias(family, variant, platform, headers, body_lines, include_common)
    existing = TEMPLATE_ALIASES.get(path)
    if existing is not None and existing != alias:
        raise ValueError(f"C++ template alias {path!r} is already registered.")
    TEMPLATE_ALIASES[path] = alias


def register_cpp_template_variants(
    directory: str,
    body: str,
    names: str,
    *,
    variant_option: str = "",
    options: tuple[tuple[str, str], ...] = (),
    guarded: bool = True,
) -> None:
    """Register C++ template aliases from an op codegen slice."""
    for path, alias in _variants(
        directory, body, names, variant_option=variant_option, options=options, guarded=guarded,
    ).items():
        existing = TEMPLATE_ALIASES.get(path)
        if existing is not None and existing != alias:
            raise ValueError(f"C++ template alias {path!r} is already registered.")
        TEMPLATE_ALIASES[path] = alias


def get_cpp_template_alias(name: str) -> TemplateAlias | HeaderCallAlias | None:
    from flagmega.compiler.ops import ensure_cpp_op_codegen_loaded

    ensure_cpp_op_codegen_loaded()
    return TEMPLATE_ALIASES.get(name)


_NATIVE_RENDER_HANDLERS = {}


def register_native_handler(platform, op, handler, *, flavor=None):
    previous = _NATIVE_RENDER_HANDLERS.setdefault((platform, op, flavor), handler)
    if previous is not handler:
        raise ValueError(f"Duplicate {platform} native render handler for {op}.")


def get_native_handler(platform, op, *, flavor=None):
    from flagmega.compiler.ops import ensure_cpp_op_codegen_loaded

    ensure_cpp_op_codegen_loaded()
    return _NATIVE_RENDER_HANDLERS.get((platform, op, flavor))


__all__ = [
    "HeaderCallAlias",
    "TEMPLATE_ALIASES",
    "TemplateAlias",
    "get_cpp_template_alias",
    "register_cpp_header_call",
    "register_cpp_template_variants",
]
