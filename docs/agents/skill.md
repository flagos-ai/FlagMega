# Developer skill

`skills/flagmega-developer/` is an agent workflow for **optimization**, not a wrapper around
the CLI. It adds scoped roles, signed revisions, profiling references, and workspace tools on
top of the compiler's stage boundaries. Use it when the task is "make this model faster and
prove it"; use the plain CLI when the task is "compile this model".

## What it is

| Piece | Contents |
| --- | --- |
| `SKILL.md` | The entry point: workflow, checklist, index, lessons. |
| `references/agents/` | Eight role definitions: orchestrator, graph expert/optimizer/profiler, kernel expert/optimizer/profiler, reviewer. |
| `references/kernel-trace-method.md` | How to capture and map kernel spans. |
| `references/workspace-layout.md` | The workspace, revision, and signature contract. |
| `assets/workspace-templates/` | Deliverables and figure templates. |
| `assets/revision-templates/` | Plan and tracking templates. |
| `assets/report-templates/` | Agent reports, optimization traces, trace entries. |
| `assets/kernel-swimlane/`, `assets/workspace-figures/` | Canonical figure schemas and examples. |
| `scripts/workspace.py`, `scripts/dashboard.py`, `scripts/validate_trace.py` | Workspace management, dashboard rendering, trace validation. |
| `scripts/render_kernel_swimlane.py`, `scripts/render_workspace_figures.py` | Figure rendering from pinned sources. |

## Install

Copy or symlink the directory into your agent's skills directory. For Codex, the default is
`$CODEX_HOME/skills` (usually `~/.codex/skills`):

```sh
mkdir -p "${CODEX_HOME:-$HOME/.codex}/skills"
cp -R skills/flagmega-developer "${CODEX_HOME:-$HOME/.codex}/skills/"
```

For a project-scoped Claude Code skill, use the project's skills directory:

```sh
mkdir -p .claude/skills
cp -R skills/flagmega-developer .claude/skills/
```

Agents that do not support skills can read
[`SKILL.md`](https://github.com/flagos-ai/FlagMega/blob/main/skills/flagmega-developer/SKILL.md) directly; it is self-contained.

## The eight roles

| Role | Owns |
| --- | --- |
| **Orchestrator** | The flow, the dashboard, assignments, leases, gates, and transitions. |
| **Graph expert** | Whether a legal, useful graph transformation exists, and its expected effect. |
| **Graph optimizer** | Implements and evaluates graph revisions. |
| **Kernel expert** | Whether a kernel-level change is worth doing, and its theoretical bound. |
| **Kernel optimizer** | Implements and evaluates kernel revisions. |
| **Graph profiler** | Captures kernel spans and builds the graph/operator evidence chain. |
| **Kernel profiler** | Runs NCU and produces the kernel-level evidence. |
| **Reviewer** | Independently verifies acceptance and seals the snapshot. |

The orchestrator writes `WORK_DIR/dashboard.md`; only the orchestrator writes it. Every
revision has a versioned plan, append-only tracking, and authentic scoped signatures. A
numerical pass, a completed build, or a theoretical bound cannot establish a milestone on
its own.

## The cycle

1. **Freeze** objective, reference, workload, environment, and acceptance; measure a baseline.
2. **Open** a milestone/revision with a plan and tracking; profile, analyze, finalize the plan.
3. **Implement and evaluate** the revision; retain every attempt and its evidence.
4. **Freeze** the declared primary result and its actual acceptance state. A new hypothesis
   starts a new revision, even if the previous one is still pending.

A clear, measured win with complete acceptance closes the milestone. A tie or a regression is
kept; it is not deleted.

## Evidence rules

- Figures are inputs to decisions, not decoration. `graph-trace.svg` shows captured start/end
  times for every executed kernel invocation, mapped back to its TIR source/callsite.
  `operator-latency.svg` derives its ranking from the same trace and identity map.
- A whole decode interval cannot supply inner-operator durations.
- Missing data stays pending; it is never zero or synthetic.
- `artifacts/` has exactly two directories: `generated/` for the latest actual codegen and
  `ir/` for the latest genuine IR dumps. Everything else lives under `.local/`.
- Performance history gets one point per revision and one per completed milestone; trials and
  repeated measurements stay in the evidence packet.

## When to use it

| Task | Use the skill? |
| --- | --- |
| Compile a model, run it, verify it | No — the CLI and [First model](../start/first-model.md) are enough. |
| Decide whether a kernel change is worth it | Yes — the expert/optimizer/profiler split is the point. |
| Produce a defensible performance report | Yes — the revision and evidence rules prevent cherry-picking. |
| Add a target or a pass | No — use [Compiler contracts](../internals/compiler-contracts.md) and `CONTRIBUTING.md`. |

## Guardrails

The skill inherits the [agent guardrails](README.md#guardrails). In addition:

- Do not claim a milestone from a plan, a build, or a bound.
- Do not reuse evidence across a changed plan, source, artifact, or workload.
- Do not render a figure without a pinned source.
- Do not let the reviewer and the optimizer be the same signature.

## Next

- [`SKILL.md`](https://github.com/flagos-ai/FlagMega/blob/main/skills/flagmega-developer/SKILL.md) — the full workflow.
- [Workspace layout](https://github.com/flagos-ai/FlagMega/blob/main/skills/flagmega-developer/references/workspace-layout.md) — revisions and signatures.
- [Benchmarking](../guides/benchmarking.md) — the measurement contract the skill assumes.
