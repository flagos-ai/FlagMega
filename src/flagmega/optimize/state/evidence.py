# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Apply trace, profile, artifact, and gate evidence events."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from flagmega.optimize import gates
from flagmega.optimize.core.errors import StateError
from flagmega.optimize.state.schema import _SHA256, _flag, _identifier, _nonempty, _require, _require_loop
from flagmega.optimize.telemetry import profile as profile_mod
from flagmega.optimize.telemetry import trace as kernel_trace_mod


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _loop_order(loop_id: str) -> tuple[int, str]:
    suffix = loop_id[1:] if loop_id.startswith("g") else loop_id
    try:
        return (int(suffix), loop_id)
    except ValueError:
        return (-1, loop_id)


def _best_known_artifact_digest(state: Mapping[str, Any]) -> str | None:
    """Return the best-scoring verified artifact for a new loop to profile.

    The latest verified build can score lower than an earlier one after a
    regression, so prefer the top measurement when it has an artifact digest.
    """

    measurements = state.get("measurements") or {}
    top = measurements.get("top")
    if isinstance(top, Mapping):
        digest = top.get("artifact_sha256")
        if isinstance(digest, str) and _SHA256.fullmatch(digest):
            return digest

    artifacts = (state.get("artifacts") or {}).get("loops") or {}
    verified = [
        cast(Mapping[str, Any], record).get("artifact_sha256")
        for _, record in sorted(artifacts.items(), key=lambda item: _loop_order(item[0]))
        if isinstance(record, Mapping)
        and record.get("verified")
        and isinstance(record.get("artifact_sha256"), str)
    ]
    if verified:
        return str(verified[-1])
    baseline = measurements.get("baseline")
    if isinstance(baseline, Mapping):
        digest = baseline.get("artifact_sha256")
        if isinstance(digest, str) and bool(_SHA256.match(digest)):
            return digest
    return None


def _job_receipt(
    state: Mapping[str, Any],
    job_id: str,
    *,
    loop_id: str | None = None,
    subject: str = "profile",
) -> Path:
    """The worker receipt proves a job succeeded; return its directory."""

    jobs = state.get("jobs") or {}
    _require(job_id in jobs, f"the {subject} cites job {job_id!r}, which was never recorded")
    job = jobs[job_id]
    _require(
        job.get("status") == "succeeded",
        f"job {job_id!r} ended as {job.get('status')!r}; a {subject} needs a succeeded job",
    )
    if loop_id is not None:
        _require(
            job.get("loop") == loop_id,
            f"job {job_id!r} was dispatched in loop {job.get('loop')!r}, not in loop {loop_id!r}",
        )
    directory_text = str(job.get("job_file") or "").strip()
    _require(
        bool(directory_text),
        f"job {job_id!r} recorded no job directory; its {subject} cannot be checked",
    )
    directory = Path(directory_text)
    receipt_path = directory / "done.json"
    _require(receipt_path.is_file(), f"{receipt_path}: the worker receipt is missing")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{receipt_path}: cannot read the worker receipt: {error}") from error
    _require(isinstance(receipt, Mapping), f"{receipt_path}: the worker receipt must be an object")
    _require(
        receipt.get("job_id") == job_id,
        f"{receipt_path}: it names job {receipt.get('job_id')!r}, not {job_id!r}",
    )
    _require(
        receipt.get("status") == "succeeded",
        f"{receipt_path}: the worker ended as {receipt.get('status')!r}",
    )
    _require(
        receipt.get("exit_code") == 0,
        f"{receipt_path}: the worker exited {receipt.get('exit_code')!r}",
    )
    return directory


def _record_profile(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Record the tool-owned profile and bind it to its job and artifact.

    The profile drives the plan, so it must be produced by a succeeded job,
    written inside that job's directory, captured from the artifact the run
    currently believes is best, and measured against an unprofiled control.
    """

    in_done = state.get("phase") == "DONE"
    _require(
        state.get("stage") == "PROFILE" or in_done,
        "profile results are recorded at the PROFILE stage (or in DONE for the final best artifact)",
    )
    final_digest = None
    if in_done:
        receipt_loop: str | None = None
        best = (state.get("measurements") or {}).get("best")
        loop_id = str((best or {}).get("loop") or "final") if isinstance(best, Mapping) else "final"
        if isinstance(best, Mapping) and gates.promotable(best):
            digest = best.get("artifact_sha256")
            if isinstance(digest, str) and _SHA256.fullmatch(digest):
                final_digest = digest
    else:
        loop = _require_loop(state)
        loop_id = str(loop["id"])
        receipt_loop = loop_id
    document = profile_mod.normalize_profile(event.get("profile"))

    job_id = _identifier(event.get("job") or document["job"]["id"], "job")
    _require(
        document["job"]["id"] == job_id,
        f"the profile names job {document['job']['id']!r}, not {job_id!r}",
    )
    job_directory = _job_receipt(state, job_id, loop_id=receipt_loop)

    path_text = _nonempty(event.get("path"), "path")
    path = Path(path_text)
    _require(path.is_absolute(), "the profile path must be absolute")
    _require(path.is_file(), f"{path}: the profile file is missing")
    _require(
        path.resolve().is_relative_to(job_directory.resolve()),
        f"{path}: the profile must be written inside job {job_id}'s directory "
        f"{job_directory}, so the receipt proves it came from that job",
    )

    expected = final_digest or _best_known_artifact_digest(state)
    _require(
        expected is not None,
        "no artifact is known yet: record the baseline with --artifact-sha256 "
        "or close a loop with a verified artifact before profiling",
    )
    artifact = document["artifact"]
    _require(
        artifact["sha256"] == expected,
        f"the profile names artifact {artifact['sha256'][:12]}, but the current best "
        f"artifact is {expected[:12]}; profile the artifact this loop would ship",
    )
    manifest = Path(artifact["path"]) / "artifact.json"
    _require(manifest.is_file(), f"{manifest}: the profiled artifact is missing")
    actual = _sha256_file(manifest)
    _require(
        actual == expected,
        f"{manifest}: its sha256 is {actual[:12]}, not {expected[:12]}; "
        "the artifact changed since capture",
    )

    _require(
        gates.hardware_ok({"hardware": document["device"]["model"]}, gates.policy_of(state)),
        f"the profile ran on {document['device']['model']!r}, which does not name the "
        f"task device {gates.policy_of(state)['device'].get('model')!r}",
    )
    overhead = float(document["control"]["overhead_pct"])
    _require(
        overhead <= profile_mod.MAX_OVERHEAD_PCT,
        f"profiling slowed the workload by {overhead:.1f}% (limit "
        f"{profile_mod.MAX_OVERHEAD_PCT:.0f}%); capture again with more warmup "
        "or fewer steps so the profile reflects the real workload",
    )
    graph_evidence = None
    if document.get("graph") is not None:
        # The timeline is evidence only when the file is the hashed one the
        # capture wrote inside this job, for the same build, with the same
        # clock and window the document pins.
        profile_mod.verify_graph_trace(
            document["graph"], job_directory=job_directory, artifact=artifact
        )
        graph_evidence = str(Path(document["graph"]["path"]).resolve())

    state["profile"] = {
        "at": now,
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
        "captured_at": document["created_at"],
        "summary": document["summary"],
        "hotspots": list(document["hotspots"]),
        "artifact_sha256": artifact["sha256"],
        "artifact_path": artifact["path"],
        "device": document["device"]["model"],
        "job": job_id,
        "loop": loop_id,
        "steps": document["steps"],
        "warmup": document["warmup"],
        "top": document["top"],
        "threshold": document["threshold"],
        "overhead_pct": overhead,
        "ttgir_evidence": (
            str(path.parent / "ttgir") if document.get("ttgir") else None
        ),
        "graph_evidence": graph_evidence,
    }


def _record_kernel_trace(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Pin the recorded swimlane of one accepted kernel's programs.

    The trace is evidence, so it is accepted only from a succeeded job of this
    loop, written inside that job's directory, taken from the artifact the
    kernel's best result came from, and pinned by the bytes the verifier reads.
    """

    _require(
        state.get("stage") == "KERNEL_LOOPS",
        "kernel traces are recorded at the KERNEL_LOOPS stage",
    )
    loop = _require_loop(state)
    kernel_id = _nonempty(event.get("kernel"), "kernel")
    record = (state.get("kernels") or {}).get(kernel_id)
    _require(record is not None, f"kernel {kernel_id!r} is not part of the current plan")
    pin = kernel_trace_mod.normalize_pin(event.get("trace"))
    _require(
        pin["kernel"] == kernel_id,
        f"the kernel trace names kernel {pin['kernel']!r}, not {kernel_id!r}",
    )

    job_id = pin["job"]["id"]
    job_directory = _job_receipt(
        state, job_id, loop_id=str(loop["id"]), subject="kernel trace"
    )
    _require(
        Path(pin["job"]["dir"]).resolve() == job_directory.resolve(),
        f"the kernel trace cites job directory {pin['job']['dir']}, not {job_directory}",
    )
    document = kernel_trace_mod.verify_kernel_trace(
        pin, job_directory=job_directory, kernel=kernel_id
    )
    policy = gates.policy_of(state)
    _require(
        gates.hardware_ok({"hardware": document["device"]["model"]}, policy),
        f"the kernel trace was recorded on {document['device']['model']!r}, not the task device",
    )
    covered = [str(item) for item in record.get("covers") or []]
    missing_programs = [
        name for name in covered
        if not any(prog == name or prog.startswith(f"{name}_") for prog in pin["programs"])
    ]
    _require(
        not missing_programs,
        f"the kernel trace does not time program(s) the plan assigns to {kernel_id!r}: "
        f"{', '.join(missing_programs)}",
    )

    manifest = Path(document["artifact"]["path"]) / "artifact.json"
    _require(manifest.is_file(), f"{manifest}: the traced artifact manifest is missing")
    actual = _sha256_file(manifest)
    _require(
        actual == pin["artifact"]["sha256"],
        f"{manifest}: its sha256 is {actual[:12]}, not the pinned "
        f"{pin['artifact']['sha256'][:12]}; the kernel trace recorded a different artifact",
    )
    best = record.get("best")
    if isinstance(best, Mapping):
        measured = best.get("artifact_sha256")
        if isinstance(measured, str) and measured:
            _require(
                measured == pin["artifact"]["sha256"],
                f"the kernel trace describes artifact {pin['artifact']['sha256'][:12]}, "
                f"but the kernel's best result was measured on {measured[:12]}",
            )
    record["trace"] = pin


def _record_artifact(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    loop = _require_loop(state)
    _require(state.get("stage") == "INTEGRATE", "an artifact is recorded at the INTEGRATE stage")
    path = _nonempty(event.get("path"), "path")
    digest = _nonempty(event.get("artifact_sha256"), "artifact_sha256")
    _require(bool(_SHA256.match(digest)), "artifact_sha256 must be the sha256 of artifact.json")
    exit_status = event.get("verify_exit_code")
    _require(type(exit_status) is int, "verify_exit_code must be the exit code of `flagmega artifact verify`")
    verified = _flag(event.get("verified"), "verified")
    _require(verified == (exit_status == 0), "verified must match the verify exit code")
    record = {
        "path": path,
        "artifact_sha256": digest,
        "verified": verified,
        "verify_exit_code": exit_status,
        "verify_report": str(event.get("verify_report") or ""),
        "loop": loop["id"],
        "at": now,
    }
    for check in ("generalization", "architecture"):
        if check in event:
            evidence = event[check]
            _require(isinstance(evidence, Mapping), f"{check} evidence must be an object")
            _flag(evidence.get("ok"), f"{check}.ok")
            record[check] = copy.deepcopy(dict(evidence))
    state["artifacts"]["loops"][loop["id"]] = record


def _publish_artifact(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    entry = _nonempty(event.get("entry"), "entry")
    output = _nonempty(event.get("output"), "output")
    artifact_path = _nonempty(event.get("artifact_path"), "artifact_path")
    digest = _nonempty(event.get("artifact_sha256"), "artifact_sha256")
    _require(bool(_SHA256.match(digest)), "artifact_sha256 must be the sha256 of artifact.json")
    files = event.get("files")
    _require(isinstance(files, Mapping) and bool(files), "published artifact entry must list at least one file")
    published = state.setdefault("artifacts", {}).setdefault("published", {})
    published[entry] = {
        "entry": entry,
        "output": output,
        "artifact_path": artifact_path,
        "artifact_sha256": digest,
        "files": {str(k): str(v) for k, v in sorted(files.items())},
        "at": now,
    }


def _record_gate(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Store a diagnostic evaluation; transition receipts live in ``gates``."""

    stage = str(event.get("stage") or "").lower()
    _require(stage in gates.GATE_STAGES, f"stage must be one of {', '.join(gates.GATE_STAGES)}")
    state["diagnostics"][stage] = gates.evaluate(state, stage, now)
