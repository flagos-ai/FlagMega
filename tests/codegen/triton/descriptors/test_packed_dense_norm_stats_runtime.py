# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 execution coverage for packed projection/residual/RMS-statistics."""

import pytest

from flagmega.artifacts import write_artifact
from flagmega.importer import MemoryCheckpoint, TensorInfo
from flagmega.ir import DType
from flagmega.runtime import load
from tests.devices import is_nvidia_sm90
