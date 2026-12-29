# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Outline AMD device definitions and compact repeated layer dispatch."""

import hashlib
import re

_LAYER_CALL = re.compile(r"^ *(_flagmega_function_\w+)\((.*)\);$")


_BARE_POINTER = re.compile(r"(?:reinterpret_cast<[^<>]+ \*>\(workspace\)|workspace)")


def _layer_arguments(text: str) -> tuple[str, tuple[int, ...]]:
    # Split the rendered call into its shape and its integer literals.
    arguments, depth, start = [], 0, 0
    for position, character in enumerate(text):
        depth += character in "("
        depth -= character in ")"
        if character == "," and depth == 0:
            arguments.append(text[start:position].strip())
            start = position + 1
    arguments.append(text[start:].strip())
    literals: list[int] = []

    def hole(match):
        literals.append(int(match[1]))
        return f"ftt_row[{len(literals) - 1}]"

    def flag(match):
        literals.append(int(match[0] == "true"))
        return f"(ftt_row[{len(literals) - 1}] != 0)"

    arguments = [re.sub(r"^(?:true|false)$", flag, argument) for argument in arguments]
    shape = [re.sub(r"\b(\d+)LL\b", hole, f"({argument} + 0LL)" if _BARE_POINTER.fullmatch(argument) else argument)
             for argument in arguments]
    return ", ".join(shape), tuple(literals)


def fold_layer_calls(body: str) -> str:
    """Run a chain of layer calls as one loop over a constant argument table.

    Each device function then has a single call site and is inlined there. An
    outlined call saves every callee-saved VGPR of every lane to memory, which
    costs more than the barriers of the whole layer.
    """
    lines = body.split("\n")
    calls = [index for index, line in enumerate(lines) if _LAYER_CALL.match(line)]
    if len(calls) < 4:
        return body
    between = [
        "\n".join(line for line in lines[left + 1:right] if line.strip() and not line.lstrip().startswith("//"))
        for left, right in zip(calls, calls[1:], strict=False)
    ]
    # One barrier between layers, possibly after its code prefetch; reject unbalanced braces.
    statements = between[0].count(";") - between[0].count("ftt::arch::prefetch_code(")
    if len(set(between)) != 1 or statements != 1 or "{" in between[0] or "}" in between[0]:
        return body
    shapes: dict[tuple[str, str], int] = {}
    rows = []
    for index in calls:
        name, text = _LAYER_CALL.match(lines[index]).groups()
        shape, literals = _layer_arguments(text)
        rows.append((shapes.setdefault((name, shape), len(shapes)), literals))
    if len(shapes) * 2 > len(calls):
        return body
    # Most pointers of a layer move by the same amount from one layer to the
    # next, so a row only stores the distinct displacements from the first
    # layer of its kind: one cache line instead of several.
    table = [[kind] for kind, _ in rows]
    cases = []
    for (name, shape), kind in shapes.items():
        members = [index for index, row in enumerate(rows) if row[0] == kind]
        base = rows[members[0]][1]
        columns: dict[tuple[int, ...], int] = {}
        values = []
        for position, first in enumerate(base):
            moved = tuple(rows[index][1][position] - first for index in members)
            if not any(moved):
                values.append(f"{first}LL")
                continue
            if moved not in columns:
                columns[moved] = len(columns)
                for index, displacement in zip(members, moved, strict=True):
                    table[index].append(displacement)
            values.append(f"(ftt_row[{columns[moved]}] + {first}LL)")
        cases.append((kind, name, re.sub(r"ftt_row\[(\d+)\]", lambda match, vals=values: vals[int(match[1])], shape)))
    width = max(map(len, table))
    text = ",\n".join(
        "        {" + ", ".join(f"{value}LL" for value in (*row, *([0] * (width - len(row))))) + "}"
        for row in table
    )
    loop = [
        f"    static constexpr long long ftt_layers[{len(rows)}][{width}] __attribute__((aligned(64))) = {{\n{text}}};",
        f"    for (int ftt_layer = 0; ftt_layer < {len(rows)}; ++ftt_layer) {{",
        "        const long long *const ftt_row = ftt_layers[ftt_layer] + 1;",
        "        switch (static_cast<int>(ftt_row[-1])) {",
    ]
    for kind, name, arguments in cases:
        loop += [f"        case {kind}:", f"    {name}({arguments});", "            break;"]
    loop += [
        "        default: break;",
        "        }",
        f"        if (ftt_layer + 1 < {len(rows)}) {{",
        between[0],
        "        }",
        "    }",
    ]
    return "\n".join((*lines[:calls[0]], *loop, *lines[calls[-1] + 1:]))


_KERNEL = re.compile(r"static FTT_DEVICE void (_flagmega_\w+)\(([^;{]*?)\) \{\n(.*?)\n\}\n", re.S)


_DECLARATION = re.compile(r"^    auto \*const (\w+) = ", re.M)


_OUTLINED = "static __device__ __attribute__((noinline)) void"


_SHARED_BODY = "// ftt-shared-body\n"


def share_kernel_bodies(text: str, kernel_symbols: frozenset[str]) -> str:
    """Emit one copy of every kernel body in a program.

    A WGP has a 32 KB instruction cache and a layer is longer than that when
    each call site is inlined, so every layer would fetch its code again. A
    template marks where its pointer declarations end; kernels that only
    differ in those pointers then call the same function.
    """
    emitted: set[str] = set()

    def rewrite(match):
        symbol, signature, body = match.groups()
        if symbol not in kernel_symbols:
            return match[0]
        if _SHARED_BODY not in body:
            return match[0].replace("static FTT_DEVICE void", _OUTLINED, 1)
        head, shared = body.split(_SHARED_BODY, 1)
        names = _DECLARATION.findall(head)
        name = "ftt_shared_" + hashlib.sha256(("|".join(names) + shared).encode()).hexdigest()[:16]
        definition = ""
        if name not in emitted:
            emitted.add(name)
            types = ", ".join(f"class T{index}" for index in range(len(names)))
            parameters = ", ".join(f"T{index} *const {pointer}" for index, pointer in enumerate(names))
            definition = (
                f"template <{types}>\n{_OUTLINED} {name}({parameters}, unsigned int *ftt_grid_barrier) "
                f"{{\n{shared}\n}}\n\n"
            )
        barrier_arg = "ftt_grid_barrier" if "ftt_grid_barrier" in signature else "nullptr"
        call = f"    {name}({', '.join(names)}, {barrier_arg});"
        if "block_index" in head:
            head = "\n    const ftt::dim_t block_index = ftt::arch::block_id();" + head
        return f"{definition}static FTT_DEVICE void {symbol}({signature}) {{\n{head}{call}\n}}\n"

    return _KERNEL.sub(rewrite, text)
