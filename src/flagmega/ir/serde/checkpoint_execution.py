# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Load trusted Python IR and validate its declared checkpoint headers."""

import runpy
from pathlib import Path

from flagmega.errors import CheckpointError
from flagmega.ir.core.model import IRModule
from flagmega.ir.core.verify import verify_module


def _execute_checkpoint(checkpoint: Path, *, verify: bool = True) -> tuple[IRModule, dict[str, object]]:
    from flagmega.ir.serde.constructors import migrate_checkpoint_constructors

    try:
        with migrate_checkpoint_constructors():
            namespace = runpy.run_path(str(checkpoint))
    except BaseException as error:
        raise CheckpointError(f"Failed to execute trusted IR checkpoint {checkpoint}: {error}") from error
    module = namespace.get("MODULE")
    if not isinstance(module, IRModule):
        raise CheckpointError(f"IR checkpoint {checkpoint} must define MODULE: IRModule.")
    if namespace.get("FLAGMEGA_IR_VERSION") != module.ir_version:
        raise CheckpointError(f"IR checkpoint {checkpoint} version header does not match MODULE.")
    if namespace.get("DIALECT") != module.dialect or namespace.get("STAGE") != module.stage:
        raise CheckpointError(f"IR checkpoint {checkpoint} dialect/stage headers do not match MODULE.")
    return (verify_module(module) if verify else module), namespace
