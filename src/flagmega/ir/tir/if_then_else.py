# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.types import DType
from flagmega.ir.tir.base import TIRStmt, TIRValue, tir_node
from flagmega.ir.tir.sequential import Sequential


@tir_node("if_then_else")
@dataclass(frozen=True)
class IfThenElse(TIRStmt):
    condition: TIRValue
    then_body: Sequential
    else_body: Sequential = Sequential()

    def __post_init__(self) -> None:
        if self.condition.type.rank != 0 or self.condition.type.dtype != DType.BOOL:
            raise IRSchemaError("TIR IfThenElse condition must be a scalar bool.")


__all__ = ["IfThenElse"]
