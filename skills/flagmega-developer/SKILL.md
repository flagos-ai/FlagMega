---
name: flagmega-developer
description: Run a FlagMega optimization as a code-enforced workflow — measure SOTA, plan at graph level, converge kernels, prove every number — with the `flagmega opt` state machine and dispatched codex experts. Use when the task is "make this model faster and prove it" on a named device.
---

# FlagMega optimization

The workflow lives in the `flagmega opt` state machine, not in this file. The
machine refuses illegal steps, binds every candidate to a verified artifact
digest, and moves `best` only on a gain outside the noise band. Your job is to
drive it and to dispatch the work; when this document and the CLI disagree,
the CLI is right.

## Your role

You are the **orchestrator**. You dispatch, report, and ask; you do not write
kernels or plans yourself. Two expert roles produce plans, `codex exec` jobs
implement them, and the orchestrator refreshes the figures with
`flagmega opt figures collect` after every loop close; `opt report` refreshes
them again before recording.

| Who | Model | Writes |
| --- | --- | --- |
| You, orchestrator | the session model | Questions, dispatches, and reports through `flagmega opt` |
| Graph expert | Opus 5.5 xhigh | `plan.json`, per-op SOTA pins, the graph rationale |
| Kernel expert | Opus 5.5 xhigh | Per-kernel targets, a bound, the approach |
| Executors (one per plan or kernel) | `codex exec` `gpt-6.2-sol`, effort `high` (`xhigh` only for open-ended root-cause debugging) | Code, measurements, `result.json` |
| Collector | `codex exec` | `flagmega opt figures collect` output only |

Prompt files for each role are in [`assets/prompts/`](assets/prompts/); dispatch
them unchanged, filling only the bracketed fields. An expert writes a plan and
a rationale — never a performance number. Only a dispatched job that ran on the
task device produces numbers, and only `flagmega opt measure` records them.

## Every turn

1. Run `flagmega opt brief` and do what its last line says.
2. Change the run only through `flagmega opt` commands.
3. Start long work with `flagmega opt dispatch`, then
   `flagmega opt wait --any` in the background, and end the turn. Never poll:
   with jobs running, `sleep`, `watch`, `tail -f`, and short `opt wait
   --timeout` slices are refused by the project hook, and so is a turn that
   ends with no waiter.
4. Ask the user with `flagmega opt block --question ... --option ...`; never
   invent an answer to a gate you cannot pass.
5. Quote numbers only as `flagmega opt status` or `gate` prints them.

## Before the first number

Fill the task contract. `flagmega opt init` writes a draft with `ASK` where the
user must decide (checkpoint, device, metric boundary, target); ask for those,
then `flagmega opt init --answers '<json>' --apply`. The frozen contract is
what every gate reads. You cannot re-freeze a run that has started.

`flagmega opt init --work-dir DIR` keeps the live task, state, jobs, loop plans,
executor briefs, shared caches (`rdata`, `triton-seed`, `integrity`),
intermediate per-kernel trial artifacts, and generated figures under
`DIR/.local/` (`DIR/.local/optimize/...`), with `/.local` and packed binary
assets (`**/assets/*.bin`, `.flagmega-rdata-cache/`) in `DIR/.gitignore`. Never
place scratch `plans/`, `briefs/`, `.cache/`, or uncurated multi-gigabyte trial
artifacts directly at the top level of `DIR/`. Commit only curated reviewable
outputs from `DIR/artifacts/`, benchmark/numerics scripts, and published figure
bundles from `DIR/figures/`. Legacy runs that still have `DIR/optimize/` should
be migrated to `DIR/.local/optimize/` when no jobs are running.

`examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti/` is a full worked run on one
RTX 5060 Ti. Start your work dir from it when the task is similar.

## Phase 1 — match SOTA, then stop

Measure the baseline, then the SOTA end-to-end reference on the same workload
and boundary. The graph expert maps SOTA's fused operators onto the IR and
names the kernels; the kernel expert gives each one a target at 95% of its SOTA
counterpart. Each kernel is a small loop: attempt, dispatch, measure, dispute
or accept. Then integrate, build, `flagmega opt loop artifact` (which runs
`flagmega artifact verify` itself), measure the candidate, decide.

The stage-1 gate is both per operator and end to end at `goal.sota.ratio`. If
it does not pass, `flagmega opt decide` says `s1_blocked` and the run pauses on
you: report the measured gap, then ask the user whether to extend stage 1,
waive named failing checks, or stop.

## Phase 2 — free optimization

Once SOTA is matched, stop mirroring it. Graph-level hypotheses (fusion,
tiling, layout, precision, scheduling) open big loops; kernel-level attempts
fill each loop. The run stops on the task's stop condition, after three
consecutive no-gain loops, on budget, or when the user says stop.

## Profiling

A loop starts with a tool-owned profile: `flagmega opt profile capture` runs
the artifact inside a dispatched job, then `flagmega opt profile --file ...
--job ...` records its derived hotspot table. The table comes from device
time, not from an agent's opinion. See
[`references/profiling.md`](references/profiling.md).

## Measurements

A measurement carries at least two runs on the task device; its value is the
statistic of those runs, and `--value` must agree with them. End-to-end
measurements use the task's metric, unit, boundary, and direction; per-operator
ones state a direction. Candidates and kernel results state `--numerics pass`
or `fail`. A number measured elsewhere is a different result, not a
comparison. See [`references/measurement.md`](references/measurement.md).

## Figures and the dashboard

Never draw a figure by hand. Derive them from the recorded state:

```sh
flagmega opt figures collect     # sources, SVGs, and dashboard.md in the run directory's figures/ folder
flagmega opt figures publish     # a bundle in the work directory's figures/ folder for new runs
```

The history and comparison charts always plot decode throughput in tokens/s,
even when the task is scored on another metric; a kernel chart keeps its own
metric. Every plotted value is recomputed at render time from the job's raw
per-run times (`runs_ms`) and pins a snapshot of the state, so no number can be
typed in; a measurement without raw times is drawn as a reason. Run this after every
loop close to keep the dashboard current; `opt report` refreshes the figures
again, so no recorded report can lack them. The collector role, when used, only
summarizes the result.

## When something is wrong

`flagmega opt brief` names the next action; `flagmega opt status --json` has
the detail. Exit codes: 10 invalid task or artifact, 30 decision required from
you, 50 artifact verification failed, 60 job or resource failure, 1 state. A
refused command means the state does not allow that step yet — not that the
command is broken. Read [`references/workflow.md`](references/workflow.md)
before improvising.

## Index

1. [Workflow and state machine](references/workflow.md) — phases, stages, gates, waivers, stops.
2. [Roles and prompts](references/roles.md) — who writes what, how a job returns its result.
3. [Measurement](references/measurement.md) — boundaries, runs, statistics, noise, disputes.
4. [SOTA](references/sota.md) — finding, reproducing, and pinning a reference.
5. [Figures](references/figures.md) — the collector, templates, dashboard.
6. [Kernel traces](references/kernel-trace-method.md) — the tool-recorded swimlane, its gate, and how to read it.
7. [Profiling](references/profiling.md) — capture, the schema, derived hotspots, gate evidence.
