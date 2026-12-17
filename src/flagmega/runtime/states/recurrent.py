# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recurrent state containers and constructors for runtime entry interfaces."""

from dataclasses import dataclass

from flagmega.runtime.states.gdn import create_gdn_state as create_gdn_state
from flagmega.runtime.states.kda import KdaState as KdaState, create_kda_state as create_kda_state
from flagmega.ir.state_schemas.gdn import GatedDeltaNetStateConfig as GatedDeltaNetStateConfig
from flagmega.ir.state_schemas.kda import KdaStateConfig as KdaStateConfig


@dataclass
class GatedDeltaNetState:
    convolution: object
    recurrent: object
