# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline leaf channels."""

from __future__ import annotations

import keyword
from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _identifier as _identifier
from flagmega.errors import CodegenError


def _materialize_leaf_channels(
    channels, workspaces, owned_indices, capacity, call, stem, prepared_channels, channel_plans
):
    for channel_index, channel in enumerate(channels):
        if not isinstance(channel, Mapping):
            raise CodegenError("Transfer-pipeline channel must be a mapping.")
        channel_name = str(channel.get("name", ""))
        if not channel_name.isidentifier() or keyword.iskeyword(channel_name):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} is not a Python identifier."
            )
        try:
            indices = tuple(
                int(value) for value in channel["shared_workspace_indices"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CodegenError(
                f"Pipeline channel {channel_name!r} has invalid Shared indices."
            ) from error
        if not indices or any(
            index < 0 or index >= len(workspaces) or index in owned_indices
            for index in indices
        ):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} has invalid or multiply "
                "owned Shared workspaces."
            )
        owned_indices.update(indices)
        for index in indices:
            workspace = workspaces[index]
            if (
                not workspace["shape"]
                or int(workspace["shape"][0]) != capacity
            ):
                raise CodegenError(
                    f"Pipeline stage {call.call_id!r} capacity {capacity} "
                    f"differs from Shared workspace {workspace['name']!r} "
                    "leading dimension."
                )
        channel_stem = (
            stem if len(channels) == 1
            else f"{stem}_{_identifier(channel_name)}"
        )
        prepared = prepared_channels[channel_index]
        if (
            not isinstance(prepared, Mapping)
            or str(prepared.get("name", "")) != channel_name
            or tuple(prepared.get("workspace_names", ()))
            != tuple(workspaces[index]["name"] for index in indices)
        ):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} prepared helper ABI "
                "differs from its typed workspace contract."
            )
        raw_fields = prepared.get("fields")
        if not isinstance(raw_fields, (tuple, list)) or len(raw_fields) != len(indices):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} has no one-to-one pipe fields."
            )
        fields = []
        for field, index in zip(raw_fields, indices, strict=True):
            if (
                not isinstance(field, Mapping)
                or str(field.get("workspace_name", ""))
                != str(workspaces[index]["name"])
            ):
                raise CodegenError(
                    f"Pipeline channel {channel_name!r} pipe field differs "
                    "from its Shared workspace binding."
                )
            field_name = str(field.get("name", ""))
            if not field_name.isidentifier() or keyword.iskeyword(field_name):
                raise CodegenError(
                    f"Pipeline channel {channel_name!r} field {field_name!r} "
                    "is not a Python identifier."
                )
            fields.append({
                "name": field_name,
                "workspace": workspaces[index],
            })
        channel_plans.append({
            "name": channel_name,
            "pipe_name": f"_flagmega_{channel_stem}_pipe",
            "reader_name": f"_flagmega_{channel_stem}_reader",
            "writer_name": f"_flagmega_{channel_stem}_writer",
            "capacity": capacity,
            "fields": fields,
        })
