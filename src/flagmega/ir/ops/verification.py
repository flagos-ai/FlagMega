# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declare when a verifier depends only on local inputs."""

from __future__ import annotations


def context_independent_verifier(function):
    """Declare verification dependent only on a node and its local inputs.

    Ambient stage/dialect/entry may be used to report errors, but must not
    affect validity. Overrides require their own declaration.
    """
    function._flagmega_context_independent = True
    return function
