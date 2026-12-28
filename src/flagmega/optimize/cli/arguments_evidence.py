# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register evidence optimization command arguments."""

from __future__ import annotations

import argparse

from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize.telemetry import profile as profile_mod
from flagmega.optimize.telemetry import trace as kernel_trace_mod


def _register_evidence_arguments(subparsers):
    from flagmega.optimize.cli.arguments import _json_option

    measure = subparsers.add_parser("measure", help="Record one measurement from its timing runs")
    measure.add_argument("--work-dir")
    measure.add_argument("--kind", required=True, choices=state_mod.MEASUREMENT_KINDS)
    measure.add_argument("--run", dest="runs", action="append", type=float,
                         help="One timing run; repeat for every run (at least two to verify)")
    measure.add_argument("--value", type=float,
                         help="Optional cross-check: must equal the --statistic of the runs")
    measure.add_argument("--statistic", choices=gates.STATISTICS, default="median")
    measure.add_argument("--metric")
    measure.add_argument("--unit")
    measure.add_argument("--boundary")
    measure.add_argument("--hardware")
    measure.add_argument("--software")
    measure.add_argument("--precision")
    measure.add_argument("--workload")
    measure.add_argument("--status", default="verified", choices=state_mod.MEASUREMENT_STATUSES)
    measure.add_argument("--numerics", choices=("pass", "fail"))
    measure.add_argument("--direction", choices=("higher", "lower"))
    measure.add_argument("--artifact-sha256")
    measure.add_argument("--job", help="The job that produced the measurement")
    measure.add_argument("--runs-document", help="Timing JSON path relative to the job directory (default: runs.json)")
    measure.add_argument("--id")
    measure.add_argument("--kernel")
    measure.add_argument("--note")
    _json_option(measure)

    profile = subparsers.add_parser(
        "profile",
        help="Capture or record profiling evidence",
        description=(
            "`opt profile capture` runs the artifact on a leased GPU and writes a "
            "flagmega.profile/v1 document inside the job directory. `opt profile "
            "--file ... --job ...` validates one and records it for this loop."
        ),
    )
    profile.add_argument("--work-dir")
    profile.add_argument("--file", help="Recorded flagmega.profile/v1 JSON")
    profile.add_argument("--job", help="The job that produced the profile")
    profile_subparsers = profile.add_subparsers(dest="profile_command")
    profile_capture = profile_subparsers.add_parser(
        "capture", help="Capture the default operator profile for one artifact"
    )
    profile_capture.add_argument("--work-dir", default=argparse.SUPPRESS)
    profile_capture.add_argument("--artifact", required=True, help="Executable artifact directory")
    profile_capture.add_argument("--input", action="append", required=True, dest="inputs",
                                 help="Tensor file bound to one prepare() slot; repeat once per slot, "
                                      "or pass one dict/tuple .pt bundle; per-step inputs repeat the set")
    profile_capture.add_argument("--output",
                                 help="Profile directory inside the job directory (default: $FLAGMEGA_JOB_DIR/profile)")
    profile_capture.add_argument("--device", help="PyTorch device (default: npu:0 for Ascend tasks, cuda:0 otherwise)")
    profile_capture.add_argument("--steps", type=int, default=profile_mod.DEFAULT_STEPS)
    profile_capture.add_argument("--warmup", type=int, default=profile_mod.DEFAULT_WARMUP)
    profile_capture.add_argument("--top", type=int, default=profile_mod.DEFAULT_TOP)
    profile_capture.add_argument("--threshold", type=float, default=profile_mod.DEFAULT_THRESHOLD_PCT)
    profile_capture.add_argument("--trace", action="store_true", help="Also export a chrome trace")
    profile_capture.add_argument(
        "--no-ttgir", action="store_true",
        help="Skip TTGIR evidence collection for every compiled program (not recommended)")
    profile_capture.add_argument(
        "--no-graph", action="store_true",
        help="Skip the whole-model device graph trace (not recommended: the graph plan needs it)")
    profile_capture.add_argument("--json", action="store_true", dest="json_output",
                                 default=argparse.SUPPRESS)
    _json_option(profile)

    kernel = subparsers.add_parser(
        "kernel",
        help="Capture or record per-kernel evidence",
        description=(
            "A kernel swimlane is the device timeline of one planned kernel's programs "
            "inside one untimed decode step. `opt kernel trace` writes it inside the "
            "dispatched job that runs it; `opt kernel record` pins that file once the job "
            "succeeded, because a running job cannot record evidence about itself."
        ),
    )
    kernel.add_argument("--work-dir")
    kernel_subparsers = kernel.add_subparsers(dest="kernel_command")
    kernel_trace_parser = kernel_subparsers.add_parser(
        "trace", help="Time one artifact's kernel inside a dispatched job and write its swimlane"
    )
    kernel_trace_parser.add_argument("--work-dir", default=argparse.SUPPRESS)
    kernel_trace_parser.add_argument("--kernel", required=True, help="The planned kernel id")
    kernel_trace_parser.add_argument("--artifact", required=True, help="Executable artifact directory")
    kernel_trace_parser.add_argument("--input", action="append", required=True, dest="inputs",
                                     help="Tensor file bound to one prepare() slot; repeat once per slot, "
                                          "or pass one dict/tuple .pt bundle; per-step inputs repeat the set")
    kernel_trace_parser.add_argument("--program", action="append", dest="programs",
                                     help="A program this kernel covers; repeat it (default: the plan's covers)")
    kernel_trace_parser.add_argument(
        "--output", help="Trace directory inside the job directory (default: $FLAGMEGA_JOB_DIR/kernel-trace)"
    )
    kernel_trace_parser.add_argument(
        "--device", help="PyTorch device (default: npu:0 for Ascend tasks, cuda:0 otherwise)"
    )
    kernel_trace_parser.add_argument("--warmup", type=int, default=kernel_trace_mod.DEFAULT_WARMUP)
    kernel_trace_parser.add_argument("--json", action="store_true", dest="json_output",
                                     default=argparse.SUPPRESS)
    kernel_record_parser = kernel_subparsers.add_parser(
        "record", help="Pin a trace file written by `opt kernel trace` inside a succeeded job"
    )
    kernel_record_parser.add_argument("--work-dir", default=argparse.SUPPRESS)
    kernel_record_parser.add_argument(
        "--file", required=True, help="The kernel-trace JSON written inside the job"
    )
    kernel_record_parser.add_argument(
        "--job", required=True, help="The job that wrote the file; it must have succeeded"
    )
    kernel_record_parser.add_argument("--json", action="store_true", dest="json_output",
                                      default=argparse.SUPPRESS)
    _json_option(kernel)

    analyze = subparsers.add_parser(
        "analyze",
        help="Analyze the loop's artifact with the rule packs frozen at stage 1",
        description=(
            "Runs the frozen ruleset over the artifact the loop would ship, writes "
            "optimize/analysis/<loop>/<subject>.{json,md}, and records the findings. "
            "Every open finding then needs a disposition (`fix` or `accept`) in the plan."
        ),
    )
    analyze.add_argument("--work-dir")
    analyze.add_argument(
        "--artifact", help="Artifact directory (default: the profiled artifact, then the loop artifact)"
    )
    analyze.add_argument(
        "--ttgir-evidence", help="Pinned TTGIR evidence directory (default: the profile's)"
    )
    _json_option(analyze)
