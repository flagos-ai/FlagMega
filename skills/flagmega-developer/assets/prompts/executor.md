# Executor — [UNIT] ([LABEL])

You implement one planned change and measure it. Work in `[WORKTREE]`. You
write code, run the command you were given, and report what happened — every
run, including failures.

## Task

[TASK]

## Inputs

- Plan or kernel brief: `[BRIEF_PATH]`.
- Device: [DEVICE]; the job holds the lease for `CUDA_VISIBLE_DEVICES` as set.
- Numerical gate (must pass before any timing): [NUMERICS].
- Timing command (two or more runs; keep every run): [COMMAND].

## Produce, in the job directory (`$FLAGMEGA_JOB_DIR`)

1. `runs.json` — `{"command": "<argv>", "runs": [<every timing value>], "unit": "[UNIT]",
   "environment": {"gpu": "<nvidia-smi name>", "driver": "...", "torch": "...", "flagtree": "<rev>"}}`.
2. `result.json`:

```json
{"status": "succeeded", "summary": "<one line: what changed and what the runs show>",
 "numerics": "pass", "runs_file": "runs.json",
 "artifact": "<artifact dir if you built one, else null>",
 "files": ["<every file you changed>"], "notes": "<anything surprising>"}
```

Use `"status": "succeeded"` whenever the build, verification, numerical gate,
and timing commands ran cleanly and produced valid `runs.json` measurements
(even if the measured number missed the SOTA target, so `flagmega opt measure`
can record the attempt); use `"status": "failed"` and say why only when the
build, artifact verification, the numerical gate, or the timing command itself
fails/crashes.

## Fast-Iteration Rules (`KERNEL_LOOPS`)

- Resolve `REPO_ROOT="$(git rev-parse --show-toplevel)"` and ensure
  `$REPO_ROOT/src` precedes any other checkout on `PYTHONPATH` so `--worktree`
  jobs test and compile their own worktree.
- Validate standalone GPU operator parity (`<= 1e-5` vs reference/baseline) and
  run standalone micro-benchmark geometry sweeps (`tile / warps / maxnreg`,
  zero spills) *before* building a full-model executable; build the full-model
  artifact **once** for the winning configuration.
- Reuse shared `--rdata-cache-dir` and `--checkpoint-integrity-report` (do not
  pass `--no-rdata-cache` unless debugging weight packing), and pre-seed
  `$FLAGMEGA_JOB_DIR/triton-cache` from the shared warmed cubin seed directory
  when available so unmodified background programs hit cache.
- Run targeted unit tests while iterating and the full non-GPU CPU suite once
  before finishing; skip redundant baseline E2E re-runs in `KERNEL_LOOPS`, run
  heavy `ncu --set full` only when the target was missed and stall diagnosis is
  needed, and keep `report.md` concise (`<= 100` lines of tables and log paths).

## Rules

- Use the FlagMega CLI for compiler actions (`flagmega compile ... --emit-executable`,
  `flagmega artifact verify`); edit the Python IR or the compiler source, never
  `generated_kernels.py`, `artifact.json`, `.script` companions, or packed images.
- Run `flagmega artifact verify <dir>` before you time an artifact; if it fails, stop and report.
- Never write `optimize/state/`, `optimize/jobs/` outside your own job directory, or the frozen task.
- Never round, average away, or drop a run. Do not compare against a number measured on another device.
- Do not start other jobs; ask for them in `notes`.
