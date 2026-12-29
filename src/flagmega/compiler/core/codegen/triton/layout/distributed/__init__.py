# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic distributed mesh coordinate, ownership, and writer-mask layout helpers."""

from .boxing_coordinates import (
    _compact_source_coordinates as _compact_source_coordinates,
)
from .boxing_coordinates import (
    _physical_component_owner as _physical_component_owner,
)
from .boxing_groups import (
    _linear_owner_expression as _linear_owner_expression,
)
from .boxing_groups import (
    _partial_group_owner_expression as _partial_group_owner_expression,
)
from .boxing_groups import (
    _partial_group_owner_expression_for_axes as _partial_group_owner_expression_for_axes,
)
from .boxing_groups import (
    _single_partial_hierarchy_axis as _single_partial_hierarchy_axis,
)
from .boxing_placement import (
    _chip_local_owner_group as _chip_local_owner_group,
)
from .boxing_placement import (
    _mesh_coordinate as _mesh_coordinate,
)
from .boxing_placement import (
    _mesh_rank as _mesh_rank,
)
from .boxing_split_policy import (
    _invert_split_axis as _invert_split_axis,
)
from .boxing_split_policy import (
    _invert_split_policy as _invert_split_policy,
)
from .boxing_unique_writer import (
    _distributed_unique_writer_active as _distributed_unique_writer_active,
)
from .boxing_unique_writer import (
    _owner_local_operand_offset as _owner_local_operand_offset,
)
from .boxing_writers import (
    _canonical_writer_active as _canonical_writer_active,
)
from .boxing_writers import (
    _chip_local_unique_writer_active as _chip_local_unique_writer_active,
)
from .boxing_writers import (
    _exclusive_participation_active as _exclusive_participation_active,
)
from .boxing_writers import (
    _tensor_output_writer_active as _tensor_output_writer_active,
)
