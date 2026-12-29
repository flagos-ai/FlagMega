# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validation for typed vector and matrix engine switches."""

from collections.abc import Mapping

from flagmega.errors import CodegenError


def validate_core_launch_options(options: Mapping[str, object]) -> dict[str, object]:
    """Validate the target-owned Cube/Vector compile switches stored in a launch."""
    if not isinstance(options, Mapping):
        raise CodegenError("Core launch options must be a mapping.")
    for name, value in options.items():
        if name == "set_workspace_multibuffer":
            valid = type(value) is int and value in (2, 4)
        elif name in {"enable_hivm_auto_cv_balance", "unit_flag"}:
            valid = value is None or type(value) is bool
        else:
            valid = False
        if not valid:
            raise CodegenError(f"Invalid Core launch option {name!r} with value {value!r}.")
    return dict(options)
