# Contributing to FlagMega

FlagMega is a compiler and runtime for FlagTree. Contributions are welcome: bug reports,
documentation fixes, tests, importer support, target support, and compiler changes.

By contributing, you agree that your contribution is licensed under
[Apache License 2.0](LICENSE).

## Before you start

- Read [`AGENTS.md`](AGENTS.md) if you use a coding agent; it is the short contract for
  working in this repository.
- Read [`docs/README.md`](docs/README.md) for the documentation map.
- For a substantial change, open an issue first and describe the use case, the target, and
  the acceptance criterion. A failed experiment is easier to accept than a surprise refactor.

## Development setup

FlagTree first, FlagMega second, at the pinned revision:

```sh
git clone https://github.com/flagos-ai/FlagTree.git
git -C FlagTree checkout "$(cat FlagMega/ci/flagtree-ref.txt)"
python -m pip install -r FlagTree/python/requirements.txt
env -u FLAGTREE_BACKEND FLAGTREE_TLE=1 python -m pip install ./FlagTree

git clone https://github.com/flagos-ai/FlagMega.git
cd FlagMega
python -m pip install -e '.[test]'
```

`python -m pip install -e '.[safetensors,gguf,chat,test]'` installs every extra. For a
source-only loop, `PYTHONPATH=src python -m flagmega ...` works, but do not report results
from an uninstalled tree.

## Tests

The suite is organized by subsystem under `tests/`. Markers are declared in
`pyproject.toml`:

| Marker | Meaning |
| --- | --- |
| `gpu` | Needs a physical GPU. |
| `gpu_exclusive` | Needs a GPU without another active CUDA context. |
| `multi_gpu` | Needs multiple physical GPUs. |
| `nvidia` / `amd` | Needs that backend. |
| `requires_reflink` | Needs a reflink-capable filesystem. |
| `requires_flagcx` | Needs a FlagCX-enabled FlagTree. |

CPU suite (GPUs hidden, single-threaded math libraries):

```sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -n 32 --dist worksteal -m 'not gpu and not multi_gpu'
```

Single-GPU suite on an idle device:

```sh
CUDA_VISIBLE_DEVICES=0 python -m pytest -m 'gpu and not multi_gpu'
```

`gpu_exclusive` tests run serially per GPU. Do not share a GPU between one of them and another
job.

Targeted runs are encouraged while iterating:

```sh
python -m pytest tests/cli -q
python -m pytest tests/codegen tests/runtime -q
python -m pytest tests/targets/test_amd_target.py -q
```

### What a change needs

- **Bug fix:** a regression test that fails before and passes after.
- **New importer:** a spec registration, a layer test on a small synthetic checkpoint, and a
  documented config key. Full-model support needs a full-model test or an explicit limitation.
- **New target:** registration, a CPU-constructible compile, target verification, and one
  negative case. GPU evidence is required to claim support.
- **New stage/pass:** input/output states, boundary validation, a unit test, and a pipeline
  test that reaches the next boundary.
- **Codegen change:** a test that compares emitted source or runs the kernel, plus a check
  that the manifest records the backend.
- **Documentation:** see below.

Do not weaken a verification or delete a failing test to make a change pass.

## Code layout

| Path | Responsibility |
| --- | --- |
| `src/flagmega/importer/` | Checkpoint readers and family importers. |
| `src/flagmega/ir/` | Types, operations, builders, verification, text dumps. |
| `src/flagmega/passes/`, `src/flagmega/rules/`, `src/flagmega/egraph/` | Rewrites and optimization. |
| `src/flagmega/stages.py` | The stage registry and pipeline order. |
| `src/flagmega/targets/` | Machines and target policies. |
| `src/flagmega/codegen/` | Triton and C++/FTT emission. |
| `src/flagmega/artifacts/` | Manifest, rdata, verification, module I/O. |
| `src/flagmega/runtime/`, `src/flagmega/serving/` | Execution and the chat CLI. |

The long-form engineering reference is
[`docs/internals/compiler-contracts.md`](docs/internals/compiler-contracts.md). It describes
the contracts a change must preserve; read the section you are touching before editing it.

## Documentation rules

Documentation is part of the product. A page has a job:

1. **State the outcome and the time.** "You will get … Time: …".
2. **State the prerequisites.** Link them; do not repeat an install guide.
3. **Keep commands runnable.** Assume the repository root unless the page says otherwise.
4. **End with a next step.** A page that dead-ends is a page that will rot.
5. **Do not duplicate another page's job.** Link to it.
6. **Support claims.** A performance number carries its method; a behavior claim carries a
   command or a test.
7. **Mind the language.** The canonical docs are English; `README.zh-CN.md` is the Chinese
   landing page. Keep facts in sync between them.

Before opening a PR:

```sh
python scripts/check_docs_links.py
```

It resolves every relative link in the repository and every `#anchor`, including explicit
`<a id="...">` anchors. External links are not fetched, so open the ones you added once.

The documentation site builds with MkDocs Material:

```sh
python -m pip install -r docs/requirements.txt
mkdocs serve   # or: mkdocs build --strict
```

## Pull requests

- Keep the change scoped. A refactor plus a behavior change is two PRs.
- Describe the problem, the change, and the evidence.
- Include the exact test commands and their output summary.
- State the hardware and FlagTree revision for GPU results.
- Do not commit model weights, generated artifacts, `.local/` workspaces, or benchmark
  binaries. `.gitignore` covers the common cases; check `git status` before pushing.
- Do not include secrets, private paths, or unpublished checkpoints.

### Review checklist

- [ ] The change has a test or a documented reason it cannot.
- [ ] CPU tests pass; GPU claims name the hardware and revision.
- [ ] No verification was weakened, skipped, or made optional to pass.
- [ ] Public behavior changes are documented and, if breaking, called out.
- [ ] Errors remain typed and carry the stage/node context.
- [ ] Docs links resolve and commands match the current CLI.
- [ ] The diff contains no unrelated formatting churn.

## Community

- QQ group: **1085142103** — see [docs/community/qq.md](docs/community/qq.md).
- Issues: <https://github.com/flagos-ai/FlagMega/issues>.

Ask in the group for a quick look; open an issue for anything that should be searchable
later.
