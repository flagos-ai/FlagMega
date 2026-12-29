# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.artifacts import write_artifact
from flagmega.compiler.core.importer import MemoryCheckpoint, TensorInfo
from flagmega.ir import DType
from flagmega.runtime import load
from tests.devices import require_nvidia_sm90
