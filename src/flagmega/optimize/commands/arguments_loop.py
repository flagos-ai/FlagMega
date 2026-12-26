# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register loop optimization command arguments."""

from __future__ import annotations

from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize.commands.common import VERIFY_TIMEOUT_SECONDS


def _register_loop_arguments(subparsers):
    from flagmega.optimize.commands.arguments import _json_option

    plan = subparsers.add_parser(
        "plan",
        help="Record the graph plan",
        description=(
            'Plan JSON: {"kernels": [{"id", "spec", "note", "covers": [hotspot], '
            '"sota": <sota_per_op measurement> | "no_sota": true, "no_sota_reason": "..."}], '
            '"unplanned": {hotspot: reason}, '
            '"findings": {<fingerprint>: {"disposition": "fix" | "accept", '
            '"rationale": "required for accept"}}}'
        ),
    )
    plan.add_argument("--work-dir")
    plan.add_argument("--file", required=True, help="Plan JSON (`-` reads stdin)")
    _json_option(plan)

    loop = subparsers.add_parser("loop", help="Big-loop lifecycle")
    loop_subparsers = loop.add_subparsers(dest="loop_command", required=True)

    loop_start = loop_subparsers.add_parser("start")
    loop_start.add_argument("--work-dir")
    _json_option(loop_start)

    loop_attempt = loop_subparsers.add_parser("attempt", help="Open the next small-loop attempt for a kernel")
    loop_attempt.add_argument("--work-dir")
    loop_attempt.add_argument("--kernel", required=True)
    _json_option(loop_attempt)

    loop_replan = loop_subparsers.add_parser("replan", help="Return from KERNEL_LOOPS to GRAPH_PLAN")
    loop_replan.add_argument("--work-dir")
    loop_replan.add_argument("--reason", required=True)
    _json_option(loop_replan)

    loop_advance = loop_subparsers.add_parser("advance")
    loop_advance.add_argument("--work-dir")
    loop_advance.add_argument("--to", required=True, choices=state_mod.STAGES)
    _json_option(loop_advance)

    loop_artifact = loop_subparsers.add_parser(
        "artifact", help="Run `flagmega artifact verify` and record the result for this loop"
    )
    loop_artifact.add_argument("--work-dir")
    loop_artifact.add_argument("--path", required=True, help="Artifact directory (holds artifact.json)")
    loop_artifact.add_argument("--verify-timeout", type=float, default=VERIFY_TIMEOUT_SECONDS)
    _json_option(loop_artifact)

    loop_close = loop_subparsers.add_parser("close")
    loop_close.add_argument("--work-dir")
    loop_close.add_argument("--outcome", required=True)
    loop_close.add_argument("--rationale", required=True)
    _json_option(loop_close)

    gate = subparsers.add_parser("gate", help="Evaluate a stage gate")
    gate.add_argument("--work-dir")
    gate.add_argument("--stage", required=True, choices=gates.GATE_STAGES)
    gate.add_argument("--record", action="store_true",
                      help="Store the evaluation as a diagnostic in the run state")
    _json_option(gate)

    decide = subparsers.add_parser("decide", help="Evaluate the loop decision")
    decide.add_argument("--work-dir")
    _json_option(decide)

    block = subparsers.add_parser("block", help="Ask the user and stop the clock")
    block.add_argument("--work-dir")
    block.add_argument("--question", required=True)
    block.add_argument("--option", dest="options", action="append", default=[])
    block.add_argument("--detail", default="")
    _json_option(block)

    unblock = subparsers.add_parser("unblock", help="Record the user's answer and resume")
    unblock.add_argument("--work-dir")
    unblock.add_argument("--answer", required=True)
    unblock.add_argument("--restart-loop", dest="restart_loop", action="store_true", default=None)
    unblock.add_argument("--keep-loop", dest="restart_loop", action="store_false")
    unblock.add_argument("--stage1-extra-hours", type=float)
    unblock.add_argument("--stage2-extra-hours", type=float)
    unblock.add_argument("--waive-check", dest="waive_checks", action="append",
                         help="A failing check the user's answer waives; repeat it")
    unblock.add_argument("--waive-gate", choices=gates.WAIVABLE_GATES)
    unblock.add_argument("--waive-reason")
    unblock.add_argument(
        "--waive-trace",
        dest="waive_traces",
        action="append",
        help="An accepted kernel whose swimlane the answer waives; repeat it",
    )
    unblock.add_argument(
        "--waive-finding",
        action="append",
        default=[],
        metavar="FINGERPRINT=REASON",
        help="Waive one open analysis finding while recording the answer; repeat it",
    )
    _json_option(unblock)

    waive = subparsers.add_parser("waive", help="Waive named failing checks while the user is asked")
    waive.add_argument("--work-dir")
    waive.add_argument("--gate", choices=gates.WAIVABLE_GATES)
    waive.add_argument("--check", dest="checks", action="append", default=[])
    waive.add_argument("--reason", required=True)
    _json_option(waive)

    verify = subparsers.add_parser("verify-measurement", help="Promote or dispute a measurement")
    verify.add_argument("--work-dir")
    verify.add_argument("--id", required=True)
    verify.add_argument("--status", required=True, choices=("verified", "disputed"))
    verify.add_argument("--note", default="")
    verify.add_argument("--verified-by", default=None, help="The verifier job's id, when a job produced the verdict")
    _json_option(verify)

    job = subparsers.add_parser("job", help="Background job bookkeeping")
    job_subparsers = job.add_subparsers(dest="job_command", required=True)

    job_summary = job_subparsers.add_parser("summary", help="Read a bounded summary of a job")
    job_summary.add_argument("job_id")
    job_summary.add_argument("--work-dir")
    _json_option(job_summary)

    job_record = job_subparsers.add_parser("record")
    job_record.add_argument("--work-dir")
    job_record.add_argument("--job-id", required=True)
    job_record.add_argument("--action", required=True)
    job_record.add_argument("--label", default="")
    job_record.add_argument("--pid", type=int)
    job_record.add_argument("--job-file", default="")
    job_record.add_argument("--log", default="")
    job_record.add_argument("--worktree", default="")
    _json_option(job_record)

    job_finish = job_subparsers.add_parser("finish")
    job_finish.add_argument("--work-dir")
    job_finish.add_argument("--job-id", required=True)
    job_finish.add_argument("--status", required=True, choices=("succeeded", "failed", "cancelled"))
    job_finish.add_argument("--exit-code", type=int)
    job_finish.add_argument("--error", default="")
    job_finish.add_argument("--result", default="")
    _json_option(job_finish)

    job_cancel = job_subparsers.add_parser(
        "cancel", help="Terminate a running job, release its GPU leases, and mark it cancelled"
    )
    job_cancel.add_argument("--work-dir")
    job_cancel.add_argument("--job-id")
    job_cancel.add_argument("job_id_pos", nargs="?")
    job_cancel.add_argument("--reason", default="cancelled by orchestrator")
    _json_option(job_cancel)

    finish = subparsers.add_parser("finish", help="Stop the run at the user's request")
    finish.add_argument("--work-dir")
    finish.add_argument("--reason", required=True, help="Why the user stopped the run")
    _json_option(finish)

    report = subparsers.add_parser("report", help="Record the final report")
    report.add_argument("--work-dir")
    report.add_argument("--file", required=True)
    _json_option(report)
