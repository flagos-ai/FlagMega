# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select an operation namespace without crossing backend semantics."""


def backend_for(module=None, node=None, *, target=None):
    if node is not None:
        op = node.op
        if op.startswith(("ntt.", "ftt.")):
            return op.split(".", 1)[0]
    identity = getattr(target, "backend_name", "") if target is not None else ""
    if not identity and module is not None:
        identity = module.metadata.get("target_backend", "") or module.dialect
    if "ntt" in identity:
        return "ntt"
    if "ftt" in identity:
        return "ftt"
    if module is not None:
        namespaces = {value.op.split(".", 1)[0] for value in module.nodes
                      if value.op.startswith(("ntt.", "ftt."))}
        if len(namespaces) == 1:
            return namespaces.pop()
    return "ftt"


def backend_op(module, family, node=None):
    return f"{backend_for(module, node)}.{family}"
