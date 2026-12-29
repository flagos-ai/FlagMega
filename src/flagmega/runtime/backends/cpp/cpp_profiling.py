# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manage native program traces and calibrated profiling clocks."""

from __future__ import annotations

import ctypes as ctypes
from contextlib import suppress
from pathlib import Path

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal import (
    device_context,
    device_namespace,
    hal_stream_attrs,
    is_capturing,
    stream_handle,
)


def enqueue_cpp_program_trace(self, external_arguments, *, stream, epoch):
    """Enqueue into preallocated ranges; collection is a separate completion boundary."""
    from flagmega.runtime.backends.cpp.cpp_launch import _cpp_program_stream

    self._require_prepared()
    import torch

    roots = self._cpp_program_roots(external_arguments)
    with _cpp_program_stream(torch, self._device, stream) as selected:
        frame = self._cpp_program_frame
        frame.bind(roots)
        frame.enqueue(
            stream_handle(selected),
            capturing=is_capturing(torch, self._device),
            trace_epoch=epoch,
        )


def collect_cpp_program_trace(self, stream, *, epoch):
    import struct

    import torch

    from flagmega.abi.native.program_profile import validate_observation

    frame = self._cpp_program_frame
    if (
        is_capturing(torch, self._device)
        or not frame.trace_pending
        or stream_handle(stream) != frame.stream
    ):
        raise RuntimeContractError("Trace collection requires its owned stream outside capture.")
    stream.synchronize()
    raw = self._cpp_program_trace.view(torch.uint8).cpu().numpy().tobytes()
    profile = self._cpp_library().profile
    observations = []
    for scope in profile["ranges"]:
        count, dropped = struct.unpack_from("<QQ", raw, scope["offset"])
        records = []
        for index in range(min(count, scope["capacity"])):
            values = struct.unpack_from("<QQIIII", raw, scope["offset"] + 16 + index * 32)
            record = dict(zip(("tick", "epoch", "entry_id", "invocation", "warp", "event"), values, strict=True))
            if record["epoch"] != epoch:
                raise RuntimeContractError("Trace contains a different capture epoch.")
            records.append(record)
        validate_observation(
            profile, scope, count=count, dropped=dropped,
            observed_warps=[r["warp"] for r in records], grid=scope["grid"], records=records,
        )
        observations.append(dict(scope=scope, count=count, dropped=dropped, records=records))
    # Preserve cells until the caller durably consumes this exact raw capture.
    self._cpp_trace_observation = dict(
        epoch=epoch, raw=raw, observations=observations,
        source_library_plan_identity=self._cpp_library().identity, resources=self._cpp_resource_report,
        profile=profile, timing_eligible=False,
    )
    return self._cpp_trace_observation


def acknowledge_cpp_program_trace(self, epoch, durable_pin):
    import hashlib

    observation = getattr(self, "_cpp_trace_observation", None)
    raw = Path(durable_pin["path"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (
        observation is None or observation["epoch"] != epoch or raw != observation["raw"]
        or digest != durable_pin["sha256"] or len(raw) != durable_pin["nbytes"]
    ):
        raise RuntimeContractError("Trace acknowledgement does not bind the durably retained capture.")
    self._cpp_program_frame.trace_pending = False
    self._cpp_trace_observation = None


@property
def profile_identity(self):
    from flagmega.runtime.profiling.operator_profile import loaded_identity

    return {
        **loaded_identity(self.artifact, self.manifest, self._cpp_library().path),
        **self._operator_profile_device_identity,
    }


@property
def profile_event_observation(self):
    import copy

    return copy.deepcopy(getattr(self, "_operator_profile_event_observation", None))


@property
def profile_failure(self):
    session = getattr(self, "_operator_profile_session", None)
    return None if session is None else session.failure


def attach_profile_sink(self, sink, *, failure_sink=None, stream_id=None):
    if self.codegen.get("operator_profile") is None or not callable(sink):
        raise RuntimeContractError("Profile sink requires a diagnostic artifact and callable collector.")
    if getattr(self, "_operator_profile_sink", None) is not None:
        raise RuntimeContractError("Profile sink is immutable; use a new prepared runtime.")
    if failure_sink is not None and not callable(failure_sink):
        raise RuntimeContractError("Failure sink must be callable.")
    self._operator_profile_sink = sink
    self._operator_profile_failure_sink = failure_sink
    self._operator_profile_expected_stream = stream_id
    self._operator_profile_sink_failed = False


def acknowledge_profile(self, epoch, durable_index_pin):
    self._operator_profile_session.consume(epoch, durable_index_pin)


def launch_profiled(self, external_arguments, *, stream=None):
    """One explicit eager token launch; returns complete raw bytes after stream completion.

    The caller must persist this token before the next launch. No graph path,
    timing eligibility or independent aggregation receipt is provided here.
    """
    self._require_prepared()
    self._validate_external_arguments(external_arguments)
    if self.codegen.get("operator_profile") is None:
        raise RuntimeContractError("Ordinary artifact has no diagnostic trace ABI.")
    if getattr(self, "_operator_clock_state", {}).get("pending"):
        raise RuntimeContractError("Clock observation not durably consumed; no model enqueue.")
    import torch

    namespace = device_namespace(torch, self._device)
    with device_context(torch, self._device):
        stream = namespace.current_stream(self._device) if stream is None else stream
        if not hasattr(stream, "synchronize") or not any(hasattr(stream, attr) for attr in hal_stream_attrs()):
            raise RuntimeContractError("Diagnostic collection requires an owned device stream object.")
        trace = self._operator_profile_trace
        session = self._operator_profile_session
        if str(stream.device) != str(torch.device(self._device)):
            raise RuntimeContractError("Diagnostic stream belongs to another device.")
        handle = stream_handle(stream)
        expected = getattr(self, "_operator_profile_expected_stream", None)
        if expected is not None and expected != handle:
            raise RuntimeContractError("Capture archive belongs to another stream.")
        epoch = session.reserve(
            handle, pointer=trace.data_ptr(),
            capacity=trace.numel() * trace.element_size(),
            capturing=is_capturing(torch, self._device),
        )
        pools = tuple(self._pool_values[str(p["name"])] for p in self.runtime_binding["pools"])
        scratch = getattr(self, "_cpp_scratch", None)
        if str(stream.device) != str(torch.device(self._device)):
            raise RuntimeContractError("Diagnostic stream belongs to another device.")
        events = self._operator_profile_events

        def enqueue():
            from flagmega.runtime.backends.cpp.cpp_launch import _device_pointer

            self._cpp_library().launch_profile(
                tuple(_device_pointer(v) for v in (*external_arguments, *pools)),
                handle,
                scratch=0 if scratch is None else scratch.data_ptr(),
                trace=trace.data_ptr(),
                capacity=trace.numel() * trace.element_size(),
                epoch=epoch,
                events=events,
            )

        raw = session.capture(
            enqueue,
            stream.synchronize,
            lambda: trace.view(torch.uint8).cpu().numpy().tobytes(),
            failure_sink=getattr(self, "_operator_profile_failure_sink", None),
        )
        try:
            lib = self._cpp_library()
            self._operator_profile_event_observation = {
                "event_launch_abi": "flagmega_launch_profile_events/v1",
                "epoch": str(epoch),
                "stream": str(handle),
                "device": str(self._device),
                "event_status": 0,
                "reset_inclusive_ms": lib.profile_event_elapsed(events[0], events[2]),
                "kernel_only_ms": lib.profile_event_elapsed(events[1], events[2]),
                "reset_ms": lib.profile_event_elapsed(events[0], events[1]),
                "accepted_timing_eligible": False,
            }
        except BaseException as error:
            session.fail(
                error, raw=raw, stage="event_elapsed",
                failure_sink=getattr(self, "_operator_profile_failure_sink", None),
            )
            raise
        return epoch, raw


def calibrate_profile_clock(self, iterations, seed, epoch, *, stream, failure_sink=None):
    """Normal auxiliary kernel, owned events; returns raw observation, never a passed receipt."""
    self._require_prepared()
    from flagmega.runtime.profiling.profile_clock import LADDER

    if (
        iterations not in LADDER
        or type(seed) is not int
        or not 0 <= seed < (1 << 32)
        or type(epoch) is not int
        or not 0 < epoch < (1 << 64)
    ):
        raise RuntimeContractError("Bounded clock controls required.")
    import torch

    with device_context(torch, self._device):
        if not hasattr(stream, "synchronize") or str(stream.device) != str(torch.device(self._device)):
            raise RuntimeContractError("Owned same-device stream required.")
        if self._operator_profile_session.pending or self._operator_profile_session.poisoned:
            raise RuntimeContractError("Model trace still pending/poisoned.")
        state = self._operator_clock_state
        if state["pending"]:
            raise RuntimeContractError("Clock resources pending/quarantined.")
        out = self._operator_clock_output
        events = self._operator_profile_events
        lib = self._cpp_library()
        state.update(pending=True, known_complete=False, raw=None, error=None)
        try:
            status = lib._library.flagmega_profile_clock_calibrate(
                out.data_ptr(), 32, epoch, iterations, seed, stream_handle(stream), events[0], events[1],
            )
            if status:
                raise RuntimeContractError(f"Clock enqueue failed {status}.")
            stream.synchronize()
            state["known_complete"] = True
            raw = out.view(torch.uint8).cpu().numpy().tobytes()
            state["raw"] = raw
            import struct

            start, end, observed_epoch, check = struct.unpack("<QQQQ", raw)
            if observed_epoch != epoch or end <= start:
                raise RuntimeContractError("Clock output epoch/order failed.")
            observation = {
                "iterations": iterations, "seed": seed, "epoch": str(epoch),
                "start_tick": str(start), "end_tick": str(end), "checksum": str(check),
                "event_elapsed_ms": lib.profile_event_elapsed(events[0], events[1]),
                "event_status": 0, "identity": self.profile_identity, "raw": raw,
            }
            state["epoch"] = epoch
            state["observation"] = {k: v for k, v in observation.items() if k != "raw"}
            return observation
        except BaseException as error:
            state["error"] = error
            if not state["known_complete"]:
                try:
                    stream.synchronize()
                    state["known_complete"] = True
                except BaseException as sync_error:
                    if hasattr(error, "add_note"):
                        error.add_note("Clock completion unknown: " + str(sync_error))
            if state["known_complete"] and state["raw"] is None:
                with suppress(BaseException):
                    state["raw"] = out.view(torch.uint8).cpu().numpy().tobytes()
            if callable(failure_sink):
                try:
                    state["failure_receipt"] = failure_sink(epoch, state["raw"], error, dict(state))
                except BaseException as archive_error:
                    if hasattr(error, "add_note"):
                        error.add_note("Clock failure archival failed: " + str(archive_error))
            raise


def acknowledge_clock(self, epoch, durable_pin):
    """Release calibration cells only after the exact observation is persisted."""
    import hashlib
    import json

    state = self._operator_clock_state
    if not state["pending"] or not state["known_complete"] or state.get("epoch") != epoch:
        raise RuntimeContractError("No completed matching clock observation.")
    p = Path(durable_pin["path"])
    data = p.read_bytes()
    if len(data) != durable_pin["nbytes"] or hashlib.sha256(data).hexdigest() != durable_pin["sha256"]:
        raise RuntimeContractError("Clock persistence pin drift.")
    observation = json.loads(data)
    if (
        observation.get("schema") != "flagmega.profile-clock-observation/v1"
        or observation.get("epoch") != str(epoch)
        or observation.get("raw_sha256") != hashlib.sha256(state["raw"]).hexdigest()
    ):
        raise RuntimeContractError("Wrong archived clock cells.")
    if state.get("error") is not None:
        raise RuntimeContractError("Failed calibration cannot acknowledge success.")
    for key, value in state["observation"].items():
        if observation.get(key) != value:
            raise RuntimeContractError("Persisted clock observation differs " + key)
    state["pending"] = False
