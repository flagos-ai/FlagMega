# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Base class for values in the IR type system."""


class IRType:
    def to_data(self) -> dict[str, object]:
        raise NotImplementedError
