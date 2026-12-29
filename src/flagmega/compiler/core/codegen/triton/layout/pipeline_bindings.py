# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline bindings."""

from __future__ import annotations

import keyword
from collections.abc import Mapping

from flagmega.errors import CodegenError


def _static_pipe_commits(call) -> int:
    """Return commits per invocation when the stage's tile grid is static.

    A counted loop can reuse one pipe instance only if it can advance the
    stage's iteration base by exactly the number of commits a trip issues, so
    a stage whose stream length is decided at run time (paged attention closes
    at a dynamic `sequence`) must report 0 rather than a wrong guess.
    """

    def positive(key):
        value = call.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    explicit_n, explicit_k = positive("num_n_tiles"), positive("num_k_tiles")
    if explicit_n or explicit_k:
        return (explicit_n or 1) * (explicit_k or 1)

    # Tile-descriptor stages walk `tl.range(0, capacity, step)` on each axis,
    # so the commit count is the product of the per-axis trip counts.  Both
    # axis step names appear across templates (`tile_n`/`block_n` and
    # `tile_k`/`block_k`), and an axis is only counted when both its capacity
    # and its step are statically known.
    tiles, known = 1, False
    for capacity_key, step_keys in (
        ("local_n_capacity", ("tile_n", "block_n")),
        ("local_k_capacity", ("tile_k", "block_k")),
    ):
        capacity = positive(capacity_key)
        step = next((positive(key) for key in step_keys if positive(key)), None)
        if capacity is None or step is None:
            continue
        tiles *= -(-capacity // step)
        known = True
    return tiles if known else 0


def _bind_transfer_pipeline_parameters(call: dict[str, object], raw: Mapping[str, object]) -> None:
    """Describe role-local formals from the typed transfer contract.

    Pipe endpoints and consumer-owned Shared buffers are device-function
    values, not entry ABI arguments.  Keeping their formal names on the
    prepared kernel call lets every algorithm template consume the same
    channel/workspace contract without the package planner knowing its family.
    """

    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces", ())
    if pipeline is None:
        call["pipeline_channels"] = ()
        call["pipeline_consumer_workspaces"] = ()
        call["pipeline_consumer_parameters"] = ()
        call["pipeline_producer_parameters"] = ()
        return
    if not isinstance(pipeline, Mapping) or not isinstance(workspaces, (tuple, list)):
        raise CodegenError("A transfer-pipelined TIR call requires typed Shared workspace ABI.")
    channels = pipeline.get("channels")
    consumer_indices = pipeline.get("consumer_shared_workspace_indices", ())
    if not isinstance(channels, (tuple, list)) or not channels:
        raise CodegenError("A transfer pipeline must expose at least one channel.")
    if not isinstance(consumer_indices, (tuple, list)):
        raise CodegenError("Transfer-pipeline consumer Shared workspace indices must be a sequence.")
    parameters = raw.get("parameters", {})
    for name in ("num_stages", "producer_warps", "producer_registers"):
        value = parameters.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CodegenError(f"Transfer-pipeline parameter {name!r} must be a positive integer.")
        call[name] = value

    workspace = _pipeline_workspace_lookup(workspaces)

    encoded_channels = []
    consumer_parameters = []
    producer_parameters = []
    field_overrides = call.get("pipeline_channel_field_names", {})
    if not isinstance(field_overrides, Mapping):
        raise CodegenError("pipeline_channel_field_names must map channel names to field names.")
    for channel in channels:
        if not isinstance(channel, Mapping):
            raise CodegenError("Transfer-pipeline channel must be a mapping.")
        name = str(channel.get("name", ""))
        _require_pipeline_identifier(name, "Transfer-pipeline channel")
        indices = channel.get("shared_workspace_indices")
        if not isinstance(indices, (tuple, list)) or not indices:
            raise CodegenError(f"Transfer-pipeline channel {name!r} owns no Shared workspace.")
        owned = tuple(workspace(index, f"Channel {name!r}") for index in indices)
        raw_fields = field_overrides.get(name)
        if raw_fields is None:
            field_names = ((name, ) if len(owned) == 1 else tuple(str(value["name"]) for value in owned))
        elif isinstance(raw_fields, (tuple, list)):
            field_names = tuple(str(value) for value in raw_fields)
        else:
            raise CodegenError(f"Transfer-pipeline channel {name!r} field override must be a sequence.")
        if len(field_names) != len(owned):
            raise CodegenError(f"Transfer-pipeline channel {name!r} has {len(owned)} workspaces "
                               f"but {len(field_names)} pipe field names.")
        for field_name in field_names:
            _require_pipeline_identifier(field_name, f"Transfer-pipeline channel {name!r} field")
        if len(set(field_names)) != len(field_names):
            raise CodegenError(f"Transfer-pipeline channel {name!r} has duplicate pipe fields.")
        reader = f"pipeline_{name}_reader"
        writer = f"pipeline_{name}_writer"
        encoded_channels.append({
            "name":
            name,
            "reader_parameter":
            reader,
            "writer_parameter":
            writer,
            "workspace_names":
            tuple(str(value["name"]) for value in owned),
            "fields":
            tuple({
                "name": field_name,
                "workspace_name": str(value["name"]),
            } for field_name, value in zip(field_names, owned, strict=True)),
        })
        consumer_parameters.append(reader)
        producer_parameters.append(writer)

    encoded_consumer_workspaces = []
    for index in consumer_indices:
        value = workspace(index, "Consumer")
        name = str(value["name"])
        parameter = f"pipeline_consumer_{name}"
        encoded_consumer_workspaces.append({
            "name": name,
            "parameter": parameter,
        })
        consumer_parameters.append(parameter)

    encoded_auxiliary = _bind_pipeline_auxiliary(
        pipeline, encoded_channels, encoded_consumer_workspaces, workspace, consumer_parameters
    )

    call["pipeline_contract"] = dict(pipeline)
    call["shared_workspaces"] = tuple(workspaces)
    call["pipeline_channels"] = tuple(encoded_channels)
    # A counted loop reuses one pipe instance for every trip, so it must know
    # how many iterations a single invocation consumes to keep the iteration
    # stream gap-free across trips.  Only the renderer knows the tile counts
    # that decide it, so publish the product on the encoded call.
    # Only a stage whose tile counts are known publishes a commit count. A
    # stage whose stream length is decided at run time (paged attention closes
    # at a dynamic `sequence`) must report nothing rather than a wrong guess:
    # a counted loop can only reuse one pipe instance when it can advance the
    # iteration base by exactly the number of commits each trip issues.
    call["pipeline_commits_per_invocation"] = _static_pipe_commits(call)
    call["pipeline_consumer_workspaces"] = tuple(
        encoded_consumer_workspaces
    )
    call["pipeline_consumer_parameters"] = tuple(consumer_parameters)
    call["pipeline_producer_parameters"] = tuple(producer_parameters)
    call["pipeline_auxiliary_consumer"] = encoded_auxiliary


def _pipeline_workspace_lookup(workspaces):
    def workspace(index: object, owner: str) -> Mapping[str, object]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise CodegenError(f"{owner} workspace index must be an integer.")
        try:
            value = workspaces[index]
        except IndexError as error:
            raise CodegenError(f"{owner} workspace index {index} is outside the Shared ABI.") from error
        if not isinstance(value, Mapping):
            raise CodegenError(f"{owner} Shared workspace must be a mapping.")
        name = str(value.get("name", ""))
        _require_pipeline_identifier(name, f"{owner} Shared workspace")
        return value
    return workspace


def _bind_pipeline_auxiliary(pipeline, encoded_channels, encoded_consumer_workspaces, workspace, consumer_parameters):
    auxiliary = pipeline.get("auxiliary_consumer")
    encoded_auxiliary = None
    if auxiliary is not None:
        if not isinstance(auxiliary, Mapping):
            raise CodegenError("Transfer-pipeline auxiliary consumer must be a mapping.")
        channel_indices = auxiliary.get("channel_indices")
        workspace_indices = auxiliary.get("consumer_shared_workspace_indices", ())
        if (not isinstance(channel_indices, (tuple, list)) or not channel_indices
                or not isinstance(workspace_indices, (tuple, list))):
            raise CodegenError("Auxiliary consumer channel/workspace indices must be sequences.")
        try:
            selected_channels = tuple(encoded_channels[int(index)] for index in channel_indices)
        except (IndexError, TypeError, ValueError) as error:
            raise CodegenError("Auxiliary consumer references an invalid transfer channel.") from error
        consumer_by_name = {value["name"]: value for value in encoded_consumer_workspaces}
        selected_workspaces = []
        for index in workspace_indices:
            value = workspace(index, "Auxiliary consumer")
            try:
                selected_workspaces.append(consumer_by_name[value["name"]])
            except KeyError as error:
                raise CodegenError("Auxiliary consumer references a Shared workspace not "
                                   "owned by the primary consumer.") from error
        primary_parameters = (
            "pipeline_auxiliary_start_writer",
            "pipeline_auxiliary_done_reader",
        )
        auxiliary_parameters = (
            *(value["reader_parameter"] for value in selected_channels),
            "pipeline_auxiliary_start_reader",
            "pipeline_auxiliary_done_writer",
            *(value["parameter"] for value in selected_workspaces),
        )
        encoded_auxiliary = {
            "channel_indices": tuple(int(value) for value in channel_indices),
            "consumer_shared_workspace_indices": tuple(int(value) for value in workspace_indices),
            "start_writer_parameter": primary_parameters[0],
            "done_reader_parameter": primary_parameters[1],
            "start_reader_parameter": "pipeline_auxiliary_start_reader",
            "done_writer_parameter": "pipeline_auxiliary_done_writer",
            "primary_parameters": primary_parameters,
            "parameters": auxiliary_parameters,
        }
        consumer_parameters.extend(primary_parameters)
    return encoded_auxiliary


def _require_pipeline_identifier(value: str, owner: str) -> None:
    if not value.isidentifier() or keyword.iskeyword(value):
        raise CodegenError(f"{owner} name {value!r} is not a Python identifier.")
