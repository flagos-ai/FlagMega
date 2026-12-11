# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sparse experts call rendering for bufferized Triton."""

from __future__ import annotations

from flagmega.codegen.triton.routed_bank_down_renderer import routed_bank_down_call
from flagmega.codegen.triton.routed_bank_gate_up_renderer import routed_bank_gate_up_call
from flagmega.codegen.triton.routing_renderer import routing_call
from flagmega.codegen.triton.sparse_experts.down import sparse_experts_down_call
from flagmega.codegen.triton.sparse_experts.gate_up import sparse_experts_gate_up_call
from flagmega.codegen.triton.sparse_experts.routes import sparse_experts_routes_call
