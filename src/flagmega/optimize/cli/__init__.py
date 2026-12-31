# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The ``flagmega opt`` command-line interface."""

from __future__ import annotations

from flagmega.optimize.cli.app import CHECK_ACTIONS as CHECK_ACTIONS
from flagmega.optimize.cli.app import KERNEL_KINDS as KERNEL_KINDS
from flagmega.optimize.cli.app import OPT_CLI_SCHEMA as OPT_CLI_SCHEMA
from flagmega.optimize.cli.app import VERIFY_TIMEOUT_SECONDS as VERIFY_TIMEOUT_SECONDS
from flagmega.optimize.cli.app import _current_state as _current_state
from flagmega.optimize.cli.app import _verify_artifact as _verify_artifact
from flagmega.optimize.cli.app import add_parser as add_parser
from flagmega.optimize.cli.app import main as main
from flagmega.optimize.cli.publication import _record_artifact as _record_artifact
