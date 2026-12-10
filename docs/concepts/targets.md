# Targets

A target is not just a chip name. It owns the machine model and the policies that turn an
architecture-independent graph into a physical plan: how work is split, how values are
packed, which implementations are proposed, how buffers are allocated, and which codegen
backend may emit the result.

The target is selected once per compiler invocation with `--target`; the default is
`nvidia-sm90` for convenience, so pass it explicitly in scripts.

## Matrix

| Target | Machine | Typical hardware | Codegen platform |
| --- | --- | --- | --- |
| `nvidia-sm90` | Hopper, SM90 | H100 / H800 | NVIDIA |
| `nvidia-sm89` | Ada, SM89 | L40S / RTX 4090 | NVIDIA |
| `nvidia-sm120` | Blackwell consumer, SM120 | RTX 50 series (e.g. 5060 Ti) | NVIDIA |
| `amd-gfx1100` | RDNA3 | RX 7900 / W7900 | AMD |
| `amd-gfx1201` | RDNA4 | RX 9070 | AMD |
| `iluvatar-bi-v150` | BI-V150 | Iluvatar BI-V150 | Iluvatar |

The registered names are authoritative: `python -m flagmega --help` prints the choices for
`--target`. A target name that exists in another FlagTree revision but not this build is
still an error, not an alias.

## What a target owns

| Policy | Decides |
| --- | --- |
| Capability | Register/shared-memory/vector limits and execution facts the lowerer must respect. |
| Implementation model | Which kernel implementations exist and what they cost. |
| Vectorization | The candidate lane geometries and the chosen one. |
| Packing | How weights and activations are packed, including fused layouts. |
| Distribution | SBP/placement proposals and the chosen distribution. |
| Selection | The candidate set at each decision point and the default. |
| Bufferization | Allocation policy and the default optimization level (`fast` or `optimized`). |
| TIR selection/lowering | Which TIR variant is chosen and how it is lowered. |
| Microkernels | Which microkernel candidates are proposed and selected. |
| Codegen backend | Whether the artifact may be emitted as Triton or C++. |

Because the target owns these, two targets can produce genuinely different artifacts from
the same imported IR. That is expected; a cross-target numerical comparison must use the
same numerical profile and compare within each target's own contract.

## Graph backend

Each target lowers through one of two graph backends, PyFTT or PyNTT. A target name keeps
its default backend: PyFTT on `amd-*`, `iluvatar-bi-v150` and `nvidia-sm90`, PyNTT on
`nvidia-sm120`. `--target-backend {ftt,ntt}` (or `CompileOptions.target_backend`) selects
the other backend's variant of the same target, for a model that needs it: the Qwen3.8 GDN
layers and native IQ4_XS weights lower through PyNTT, so the AMD example compiles with
`--target amd-gfx1201 --target-backend ntt`.

The choice is part of the checkpoint once a compiler stage has run: a checkpoint compiled
through a non-default backend records it in `metadata["graph_backend"]`, and `resume`,
`stage` and `compile --input` continue it through that backend without the flag. A
`--target-backend` that differs from the checkpoint's backend (recorded, or the default when
none is recorded) is rejected, since the stages already depend on the choice.

## Placement

A target that supports explicit placement can be configured with `--placement`:

```sh
flagmega compile --model "$CHECKPOINT" --full-model --mode decode-1 \
  --target nvidia-sm120 --placement cyx=4x8x16/cbb \
  --emit-executable --output "$WORK_DIR/artifact"
```

The target must implement `with_placement`; otherwise the compiler raises
`Target ... does not support explicit placements`. Placement is applied before distribution
proposal and participates in candidate identities, so it changes the decisions, not just the
launch geometry.

## Selection points

Some stages are **selection points**: they produce candidates and a default, and the chosen
candidate is recorded. You can inspect and override them without editing the graph.

```sh
flagmega candidates "$WORK_DIR/distribution_candidates.py"
flagmega select "$WORK_DIR/distribution_candidates.py" \
  --point <point-id> --candidate <candidate-id> \
  --rationale "measured better on this card" \
  --output "$WORK_DIR/selection.json"
flagmega stage auto-distributed --input "$WORK_DIR/distribution_candidates.py" \
  --target nvidia-sm120 --decisions "$WORK_DIR/selection.json" \
  --output "$WORK_DIR/distributed.py"
```

`candidates` prints each point's id, kind, owner, default, current selection, and alternatives.
`select` writes a plan bound to the candidate identity; it does not mutate the IR. The plan is
consumed by `stage --decisions`.

`--require-review` makes a selection point raise `ReviewRequired` instead of committing. This
is the hook for a human or agent review gate.

### Per-kernel launch geometry

`propose-tir` records a `launch.<node>` point when the target can prove a legal alternative
to the kernel's reviewed execution geometry. The point is a recording surface, not a closed
menu: an implementation or an agent may also author a candidate at the `selected_tir_variants`
checkpoint — a `Candidate` whose `parameters["geometry"]` is `LaunchGeometry(...).to_data()`,
bound to the selected `tir.<node>` candidate. An offered candidate is target-proven; an
authored one is a hypothesis that the numerical gate and `artifact verify` must settle. The
default is always the implementation's own geometry; every alternative changes launch knobs
only:

- `num_warps`: a power of two in `[1, 32]`, never below the warps the candidate requires.
- `maxnreg`: a multiple of 8 in `[8, 256]`.
- `max_ctas`: a smaller CTA cap on the same independent-task mapping, only under a dynamic
  execution mesh and only for a persistent program.

`lower-tir` applies the selected geometry after the distribution is frozen, so it changes
how the kernel is launched, never which data it owns. A different warp count splits a fused
program group, because the program key includes warps. When the target offers no alternative
the point is absent; add one at the `selected_tir_variants` checkpoint if the kernel needs it.

`ScheduleGeometry` is the v2 IR representation for tile, split, warp, transport, and
staging choices. Its optional `StagedTaskLaunchRecipe` describes a task domain and
per-SM residency, and resolves the grid from the device's SM count. Use
`validate_resources(capability)` to check the thread, register, and staged
shared-memory demands. Existing `LaunchGeometry` v1 checkpoints retain their
original fields and schema.

The NVIDIA Python targets accept a `DeviceTopologyProfile` or its registered ID.
The profile sets the default cooperative placement and distribution cost model.
The target's ISA capability still specifies the legal instruction and resource
limits.

## Codegen backends

The backend is a property of the artifact, not of the calling process:

| Backend | Flag | Output | Notes |
| --- | --- | --- | --- |
| Triton (default) | `--codegen-backend triton` | `generated_kernels.py` plus embedded program sources | Uses TLE for synchronization and shared memory. |
| C++ | `--codegen-backend cpp` | C++ source and a compiled shared library | Built against FTT, a C++20 header library; the library is a hashed section. |

Both consume the **same package descriptor**: buffer plan, call ABI, event schedule, and
index/predicate algebra. A package is entirely one backend; a kernel family without a C++
template fails at compile time rather than silently falling back.

The C++ path is validated on BI-V150: the full 28-layer Qwen3-1.7B decode model produced
token-identical output to the Triton path on 9-token and 47-token greedy generations. That is
a correctness result, not a cross-backend performance claim.

## Adding a target

A new target normally means:

1. A machine/capability description.
2. A `PyFttTarget` or `PyNttTarget` subclass with `name`, `policy_version`, and codegen
   platform/architecture.
3. Policy objects for distribution, vectorization, packing, selection, bufferization, and
   TIR.
4. Registration in `targets/__init__.py`.
5. Tests under `tests/targets/`, including a CPU-constructible compile and a target-specific
   verification.

Read [Compiler contracts](../internals/compiler-contracts.md) before changing a policy, and
[`CONTRIBUTING.md`](https://github.com/flagos-ai/FlagMega/blob/main/CONTRIBUTING.md) for the test requirements.

## Next

- [Numerical contracts](numerical-contracts.md) — what a profile promises and what it does not.
- [Edit and resume](../guides/edit-and-resume.md) — overriding a selection in practice.
- [Stages](../reference/stages.md) — the boundaries where target policies run.
