# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility CLI for exporting CPU GGML provider programs."""

from flagmega.export.ggml_provider import export as export
from flagmega.export.ggml_provider import main

if __name__ == "__main__":
    main()
