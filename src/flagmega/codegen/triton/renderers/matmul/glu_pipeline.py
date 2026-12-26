# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton glu pipeline."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import CodegenError


def _configure_glu_pipeline(
    raw,
    block_k,
    tile_n,
    result,
    descriptor_requests,
    descriptor_k_offset,
    descriptor_n_offset,
    descriptor_block_shape,
    descriptor_kind,
):
    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces")
    if not isinstance(pipeline, Mapping) or not isinstance(
        workspaces, (tuple, list)
    ):
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu requires typed transfer-pipeline "
            "and Shared workspace ABI metadata."
        )
    parameters = raw["parameters"]
    reduction_group = int(parameters["reduction_group"])
    consumer_warps = int(parameters["consumer_warps"])
    worker_width = int(parameters["worker_width"])
    if (
        reduction_group <= 0
        or reduction_group & (reduction_group - 1)
        or block_k % reduction_group
        or consumer_warps <= 0
        or tile_n % consumer_warps
    ):
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu has an invalid reduction/"
            "consumer partition."
        )
    threads_per_warp_n = tile_n // consumer_warps
    if threads_per_warp_n <= 0 or worker_width % threads_per_warp_n:
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu cannot partition its output tile."
        )
    threads_per_warp_k = worker_width // threads_per_warp_n
    if reduction_group % threads_per_warp_k:
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu cannot partition its reduction."
        )
    reduction_groups = block_k // reduction_group
    reduction_unroll = parameters.get("reduction_unroll", reduction_groups)
    if (
        not isinstance(reduction_unroll, int)
        or isinstance(reduction_unroll, bool)
        or reduction_unroll <= 0
        or reduction_groups % reduction_unroll
    ):
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu reduction unroll must be a "
            "positive integer divisor of its reduction groups."
        )
    result.update({
        "host_tensor_descriptor_requests": tuple(descriptor_requests),
        "gate_weight_descriptor": "gate_weight_descriptor",
        "up_weight_descriptor": "up_weight_descriptor",
        "descriptor_offsets": (
            "tl.full((), "
            f"(({descriptor_k_offset}) // 16), tl.int32)",
            "tl.full((), "
            f"(({descriptor_n_offset}) // 8), tl.int32)",
            "tl.full((), 0, tl.int32)",
            "tl.full((), 0, tl.int32)",
        ),
        "descriptor_block_shape": descriptor_block_shape,
        "descriptor_kind": descriptor_kind,
        "pipeline_contract": dict(pipeline),
        "shared_workspaces": tuple(workspaces),
        "num_stages": int(parameters["num_stages"]),
        "producer_warps": int(parameters["producer_warps"]),
        "producer_registers": int(parameters["producer_registers"]),
        "reduction_group": reduction_group,
        "reduction_groups_per_stage": reduction_groups,
        "reduction_unroll": reduction_unroll,
        "consumer_size_per_thread": (
            1,
            reduction_group // threads_per_warp_k,
        ),
        "consumer_threads_per_warp": (
            threads_per_warp_n,
            threads_per_warp_k,
        ),
        "consumer_warps_per_cta": (consumer_warps, 1),
        "consumer_warps": consumer_warps,
        "worker_width": worker_width,
        "paired_weight_fields": bool(
            parameters.get("paired_weight_fields", False)
        ),
    })
    lhs_stage_extent = parameters.get("lhs_stage_extent")
    return lhs_stage_extent, pipeline, workspaces, consumer_warps, worker_width


def _configure_glu_staged_workspaces(
    result, pipeline, descriptor_block_shape, lhs_stage_extent, workspaces, source_domain, consumer_warps, worker_width
):
    if result["paired_weight_fields"]:
        capacity = pipeline.get("capacity")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise CodegenError("Packed descriptor DenseMatMulGlu requires a positive integer pipe capacity.")
        expected_stage_shape = (capacity, *descriptor_block_shape)
        channels = pipeline.get("channels", ())
        consumer_indices = tuple(
            pipeline.get("consumer_shared_workspace_indices", ())
        )
        expected_consumer_indices = (
            (2,) if lhs_stage_extent is not None else ()
        )
        expected_workspace_count = 2 + int(lhs_stage_extent is not None)
        if (
            len(workspaces) != expected_workspace_count
            or len(channels) != 1
            or tuple(channels[0].get("shared_workspace_indices", ()))
            != (0, 1)
            or consumer_indices != expected_consumer_indices
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu paired transfer requires "
                "one two-field channel with the selected capacity and any complete "
                "LHS workspace owned by the consumer."
            )
        if tuple(
            (value.get("name"), tuple(value.get("shape", ())))
            for value in workspaces[:2]
        ) != (
            ("gate_stage", expected_stage_shape),
            ("up_stage", expected_stage_shape),
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu paired transfer Shared "
                "workspaces do not match its two descriptor tiles."
            )
        result["pipeline_channel_field_names"] = {
            "weight": ("gate", "up")
        }
    if lhs_stage_extent is not None:
        if (
            isinstance(lhs_stage_extent, bool)
            or not isinstance(lhs_stage_extent, int)
            or lhs_stage_extent != source_domain["capacity"]
            or lhs_stage_extent & (lhs_stage_extent - 1)
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu complete LHS staging "
                "requires a power-of-two extent equal to the local input "
                "capacity."
            )
        consumer_indices = tuple(
            pipeline.get("consumer_shared_workspace_indices", ())
        )
        lhs_workspace_index = (
            2 if result["paired_weight_fields"] else 1
        )
        if (
            consumer_indices != (lhs_workspace_index,)
            or len(workspaces) != lhs_workspace_index + 1
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu complete LHS staging "
                "requires one consumer-owned workspace after the weight stage."
            )
        lhs_workspace = workspaces[lhs_workspace_index]
        if (
            not isinstance(lhs_workspace, Mapping)
            or lhs_workspace.get("name") != "lhs_stage"
            or tuple(lhs_workspace.get("shape", ()))
            != (1, lhs_stage_extent)
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu LHS workspace does not "
                "match its selected staging extent."
            )
        copy_denominator = consumer_warps * worker_width * 2
        if lhs_stage_extent % copy_denominator:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu LHS copy cannot be evenly "
                "partitioned across its consumer warps."
            )
        result.update({
            "lhs_stage_extent": lhs_stage_extent,
            "input_copy_size_per_thread": (
                lhs_stage_extent // copy_denominator
            ),
        })
