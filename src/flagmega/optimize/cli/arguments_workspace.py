# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register workspace optimization command arguments."""

from __future__ import annotations

from flagmega.optimize import workers as jobs


def _register_workspace_arguments(subparsers):
    from flagmega.optimize.cli.arguments import _json_option

    init = subparsers.add_parser("init", help="Set up a work directory and draft or freeze its task contract")
    init.add_argument("--work-dir", help="The work directory (default: $FLAGMEGA_OPT_WORK_DIR, else the cwd)")
    init.add_argument("--answers", help="JSON object merged into the draft (`@file` reads a file)")
    init.add_argument("--apply", action="store_true", help="Freeze the answered contract")
    init.add_argument("--force", action="store_true", help="Rewrite an existing draft")
    _json_option(init)

    worktree = subparsers.add_parser("worktree", help="Manage isolated executor checkouts")
    worktree_subparsers = worktree.add_subparsers(dest="worktree_command", required=True)
    worktree_prepare = worktree_subparsers.add_parser("prepare", help="Prepare detached executor checkouts")
    worktree_prepare.add_argument("--work-dir")
    worktree_prepare.add_argument("--slots", type=int, help="Number of checkouts (default: max_parallel_jobs)")
    worktree_prepare.add_argument("--sync-dirty", action="store_true", help="Copy dirty src/ and tests/ files")
    _json_option(worktree_prepare)

    start = subparsers.add_parser("start", help="Pass the baseline gate and enter stage 1")
    start.add_argument("--work-dir")
    _json_option(start)

    brief = subparsers.add_parser("brief", help="Print the short workflow brief")
    brief.add_argument("--work-dir")
    brief.add_argument("--hook", action="store_true", help="Print nothing when no task is active")
    brief.add_argument("--takeover", action="store_true",
                       help="Claim the orchestrator leader lease from another live session")
    _json_option(brief)

    status = subparsers.add_parser("status", help="Print the run state summary")
    status.add_argument("--work-dir")
    _json_option(status)

    scale = subparsers.add_parser("scale", help="Set the limit on concurrent jobs for the run")
    scale.add_argument("--work-dir")
    scale.add_argument("--max-parallel-jobs", type=int, required=True)
    scale.add_argument("--reason", required=True)
    _json_option(scale)

    dispatch = subparsers.add_parser(
        "dispatch",
        help="Start a background job and record it",
        description=(
            "Codex jobs read --prompt/--prompt-file; command jobs take their argv after `--`, "
            "e.g. `flagmega opt dispatch --kind command -- python bench.py --steps 128`."
        ),
    )
    dispatch.add_argument("--work-dir")
    dispatch.add_argument("--kind", default="codex", help="Worker driver action name (default: codex)")
    dispatch.add_argument("--job-id")
    dispatch.add_argument("--label", default="")
    dispatch.add_argument("--prompt", help="Prompt text (`-` reads stdin)")
    dispatch.add_argument("--prompt-file")
    dispatch.add_argument("--resume-job", help="Continue a previous Codex job's recorded session")
    dispatch.add_argument("argv", nargs="*", help="The command for --kind command, after `--`")
    dispatch.add_argument("--worktree", help="Directory the job runs in (default: the work dir)")
    dispatch.add_argument("--gpu", help="GPU index, or 'auto' to lease free cards matching the task device")
    dispatch.add_argument("--gpus", type=int, default=0, help="How many cards `--gpu auto` leases (default 1)")
    dispatch.add_argument("--timeout", type=float, dest="timeout_s")
    dispatch.add_argument("--model", help=f"Codex model (default {jobs.DEFAULT_MODEL})")
    dispatch.add_argument("--effort", help=f"Codex reasoning effort (default {jobs.DEFAULT_EFFORT})")
    _json_option(dispatch)

    wait = subparsers.add_parser("wait", help="Block until background jobs finish")
    wait.add_argument("--work-dir")
    wait.add_argument("--job", dest="jobs", action="append")
    wait.add_argument("--any", action="store_true", help="Return when the first job finishes")
    wait.add_argument("--timeout", type=float)
    wait.add_argument("--with-brief", action="store_true", help="Include completed job summaries and the run brief")
    wait.add_argument("--follow-state", action="store_true", help="Wait through gaps between background jobs")
    wait.add_argument("--since-revision", type=int, help="Observe a state revision after this one")
    wait.add_argument("--takeover", action="store_true",
                      help="Claim the orchestrator leader lease from another live session")
    _json_option(wait)

    devices = subparsers.add_parser("devices", help="List GPUs and their leases")
    devices.add_argument("--work-dir")
    _json_option(devices)
