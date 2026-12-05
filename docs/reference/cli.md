# CLI reference

`flagmega` is the compiler's public interface. `python -m flagmega` is equivalent. Every
command prints a JSON envelope; `--json` selects the single-line machine form.

> Loading a checkpoint executes its Python builders. Only load trusted checkpoints.

## Output contract

```json
{"schema": "flagmega.cli/v1", "ok": true, "command": "verify", "...": "..."}
```

On failure:

```json
{"schema": "flagmega.cli/v1", "ok": false, "command": "compile",
 "error": {"code": "stage_error", "message": "...", "stage": "...", "node_id": null}}
```

| Stream | Success | Failure |
| --- | --- | --- |
| `--json` | One JSON object on stdout | One JSON object on stdout |
| default | Pretty JSON on stdout | `flagmega: <code>: <message>` on stderr |

Exit codes are part of the contract:

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 10 | Invalid IR or checkpoint (`IRSchemaError`, `IRVerificationError`, `CheckpointError`) |
| 20 | Unsupported selection (`UnsupportedSelectionError`) |
| 30 | Review required (`ReviewRequired`) |
| 40 | Codegen failure (`CodegenError`) |
| 50 | Artifact failure (`ArtifactError`) |
| 60 | Runtime contract violation (`RuntimeContractError`) |
| 1 | Other `FlagMegaError` or internal error |

## Commands

| Command | Purpose |
| --- | --- |
| `verify` | Load and verify a Python IR checkpoint. |
| `inspect` | Show module summary, metadata, recipes, and selections. |
| `schedule` | Show the physical call schedule of bufferized IR. |
| `diff` | Compare two checkpoints semantically. |
| `candidates` | List selection points and alternatives. |
| `select` | Write a selection override plan. |
| `import` | Import a checkpoint into editable Python IR. |
| `stage` | Run exactly one named stage. |
| `compile` | Import or load, then compile end to end. |
| `resume` | Continue from a Python checkpoint. |
| `replay` | Alias of `resume` with the same behavior. |
| `artifact verify` | Verify an artifact directory. |
| `artifact run` | Run an executable artifact on a device. |

## Shared compiler options

Accepted by `stage`, `compile`, `resume`, and `replay`:

| Option | Meaning |
| --- | --- |
| `--target NAME` | Target; default `nvidia-sm90`. Choices are the registered targets. |
| `--target-backend {ftt,ntt}` | Graph backend of the target; default is the target's own (PyFTT on AMD, Iluvatar and SM90, PyNTT on SM120). A checkpoint compiled through a non-default backend records it; `resume`, `stage` and `compile --input` continue it through that backend, and a conflicting `--target-backend` is rejected. |
| `--placement SPEC` | Explicit physical placement, e.g. `cyx=4x8x16/cbb`; target must support it. |
| `--work-dir DIR` | Dump/diagnostic directory; required when dump flags are set. |
| `--bufferize-opt-level {fast,optimized}` | Allocation policy; must be set before bufferize. |
| `--dump-flags FLAGS` | Comma-separated `pass-ir,compile,rewrite,egraph-cost,evaluator,schedule,codegen,all`. |
| `--emit-every-stage` | Compatibility alias that adds the compile dump flag. |
| `--require-review` | Stop at a selection point with exit 30. |
| `--shape-bucket-segment N` | Specialize a declared shape bucket at segment N. |
| `--require-adapter-free` | Require zero runtime representation adapters after packing/distribution. |
| `--json` | Single-line JSON output. |

Codegen options on `compile`, `resume`, `replay`:

| Option | Meaning |
| --- | --- |
| `--codegen-backend {triton,cpp}` | Executable source backend; default `triton`. |
| `--cpp-operator-profile {...}` | Separate eager diagnostic timestamps; ordinary timing is ineligible. |
| `--cpp-max-registers N` | Optional NVIDIA C++ register limit per thread (1–255). |

## verify

```sh
flagmega verify INPUT [--expect-stage STAGE] [--expect-dialect DIALECT] [--json]
```

Loads the checkpoint, runs structural verification, and prints stage, dialect, semantic hash,
entry, node/function counts, constant phase, recipes, and selection counts. `--expect-stage`
and `--expect-dialect` reject the wrong boundary.

## inspect

```sh
flagmega inspect INPUT [--json]
```

Adds module metadata, constant recipes, and full selection points (id, kind, owner, default,
selected, alternatives).

## diff

```sh
flagmega diff LHS RHS [--json]
```

Reports `equal`, added/removed/changed nodes, added/removed/changed constant recipes, and both
semantic hashes. It compares semantics, not text.

## candidates

```sh
flagmega candidates INPUT [--json]
```

Lists each selection point with its alternatives and a suggested `select` command.

## select

```sh
flagmega select INPUT --point POINT --candidate CANDIDATE --output PLAN.json \
  [--rationale TEXT] [--json]
```

Writes a plan bound to the candidate identity. It does not mutate the IR. Consume the plan
with `stage --decisions`.

## import

```sh
flagmega import --model PATH [--revision REV] [--numerical-profile NAME]
  [--layer N | --full-model] [--mode {decode-1,prefill}] [--num-tokens N]
  --output FILE.py [--json]
```

| Option | Default | Notes |
| --- | --- | --- |
| `--layer N` | 0 | One layer. |
| `--full-model` | off | The complete decoder. Mutually exclusive with `--layer` in effect. |
| `--mode` | `decode-1` | Execution phase selected at import. |
| `--num-tokens` | 1 | Static prompt length for `prefill`. |
| `--numerical-profile` | `nncase` | Import contract; recorded in metadata. |

Writes `FILE.py` and its readable companion.

## stage

```sh
flagmega stage STAGE --input FILE.py --output FILE.py \
  [--decisions PLAN.json] [compiler options]
```

Runs exactly one stage. `STAGE` must be a registered stage name. `--decisions` applies a
selection plan at the consuming stage. The output is a verified checkpoint at the stage's
output state.

## compile

```sh
flagmega compile (--model PATH | --input FILE.py) --output DIR \
  [--full-model | --layer N] [--mode ...] [--num-tokens N]
  [--numerical-profile NAME] [--revision REV]
  [--checkpoint PATH] [--stop-after BOUNDARY] [--emit-executable]
  [--checkpoint-integrity-report FILE] [--rdata-cache-dir DIR | --no-rdata-cache]
  [codegen options] [compiler options]
```

| Option | Notes |
| --- | --- |
| `--model PATH` | Import and compile in one step. |
| `--input FILE.py` | Compile an existing checkpoint. |
| `--checkpoint PATH` | Source weights for materializing rdata when compiling edited IR. |
| `--stop-after BOUNDARY` | A stage name, group name, or output state. Validated before running. |
| `--emit-executable` | Emit generated kernels; otherwise the artifact is `compiler_ir`. |
| `--revision REV` | Passed to the importer. |
| `--numerical-profile` | With `--input`, must match the saved IR. |
| `--mode` / `--num-tokens` | With `--input`, must match the saved IR. |

When `--input` is used with `--emit-executable`, a `--checkpoint` is required if the plan has
read-only data.

## resume / replay

```sh
flagmega resume --input FILE.py --output DIR \
  [--stop-after BOUNDARY] [--checkpoint PATH] [--emit-executable]
  [--checkpoint-integrity-report FILE] [--rdata-cache-dir DIR | --no-rdata-cache]
  [codegen options] [compiler options]
```

Continues from a checkpoint. It does not replay history; it runs the remaining stages.
`replay` is the same command under a second name.

## artifact verify

```sh
flagmega artifact verify PATH [--json]
```

Loads the manifest and final IR, checks the artifact/schema version, and verifies recorded
sections. It does not re-run codegen.

## artifact run

```sh
flagmega artifact run PATH --input FILE.pt [--input FILE.pt ...] \
  --output FILE.pt [--device cuda:0] [--steps N] [--json]
```

Loads a `torch.save` tensor file, runs a stateful artifact, and saves the output dictionary.
With one input, `--steps N` reuses it N times; with N inputs, each is one step. Other counts
are rejected. Requires PyTorch.

## schedule

```sh
flagmega schedule INPUT [--function NAME] [--json]
```

Requires a `bufferized_tir` checkpoint. Prints the physical call schedule and runtime binding
for the selected function.

## Examples

```sh
# Inspect a checkpoint
flagmega verify imported.py --expect-stage imported --json

# Stop before distribution commits
flagmega compile --model "$CHECKPOINT" --full-model --mode decode-1 \
  --target nvidia-sm120 --stop-after propose-distribution --output "$WORK/candidates"

# Apply a selection and continue
flagmega stage auto-distributed --input "$WORK/candidates/ir/final.py" \
  --target nvidia-sm120 --decisions "$WORK/selection.json" --output "$WORK/distributed.py"
flagmega resume --input "$WORK/distributed.py" --checkpoint "$CHECKPOINT" \
  --target nvidia-sm120 --emit-executable --output "$WORK/artifact"
flagmega artifact verify "$WORK/artifact"

# Run two steps, reusing one input tensor
flagmega artifact run "$WORK/artifact" --input step.pt --steps 2 --output out.pt
```

## Next

- [Stages](stages.md) — the names accepted by `stage` and `--stop-after`.
- [Artifact format](artifact-format.md) — what `artifact verify` checks.
- [Environment](environment.md) — variables that affect install and tests.
