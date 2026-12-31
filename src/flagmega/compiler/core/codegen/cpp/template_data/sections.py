# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Map logical C++ template names to selectors in the built-in emitters.

Core entrypoint sections live here; operator-specific sections register from
``compiler/ops/<category>/codegen/cpp/binding.py``.
"""

from __future__ import annotations


def _sections(template: str, routes: str) -> dict[str, tuple[str, str]]:
    return {
        path + ".cpp.jinja": (template + ".cpp.jinja", section)
        for section, path in (line.split() for line in routes.strip().splitlines())
    }


SECTION_HEADER_SUFFIXES: dict[str, str] = {}

TEMPLATE_SECTIONS: dict[str, tuple[str, str]] = {
    **_sections("entrypoints/call_graph", """
        host_launch entrypoints/_host_launch
    """),
    **_sections("entrypoints/cpu_worker_call_graph", """
        cpu_diagnostics entrypoints/platforms/cpu/_diagnostics
        cpu_launch entrypoints/platforms/cpu/_launch
    """),
    **_sections("entrypoints/embedded_launch", """
        embedded_launch entrypoints/platforms/espressif/esp32p4/launch
    """),
    **_sections("entrypoints/platforms/nvidia/program_launch", """
        program_launch entrypoints/program_launch
    """),
}


def register_cpp_template_sections(
    template: str,
    routes: str,
    *,
    header_suffixes: dict[str, str] | None = None,
) -> None:
    """Register C++ logical template sections from an op codegen slice."""
    for path, target in _sections(template, routes).items():
        existing = TEMPLATE_SECTIONS.get(path)
        if existing is not None and existing != target:
            raise ValueError(f"C++ template section {path!r} is already registered.")
        TEMPLATE_SECTIONS[path] = target
    if header_suffixes:
        SECTION_HEADER_SUFFIXES.update(header_suffixes)


def get_cpp_template_section(name: str) -> tuple[str, str] | None:
    from flagmega.compiler.ops import ensure_cpp_op_codegen_loaded

    ensure_cpp_op_codegen_loaded()
    return TEMPLATE_SECTIONS.get(name)


def get_cpp_section_header_suffix(component: str) -> str:
    from flagmega.compiler.ops import ensure_cpp_op_codegen_loaded

    ensure_cpp_op_codegen_loaded()
    return SECTION_HEADER_SUFFIXES.get(component, "")


__all__ = [
    "SECTION_HEADER_SUFFIXES",
    "TEMPLATE_SECTIONS",
    "get_cpp_section_header_suffix",
    "get_cpp_template_section",
    "register_cpp_template_sections",
]
