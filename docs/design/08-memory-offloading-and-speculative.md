# Memory Offloading, Weight Streaming & Speculative Decoding

> 中文版：[`08-memory-offloading-and-speculative.zh-CN.md`](08-memory-offloading-and-speculative.zh-CN.md)

**Outcome and time.** In 15 minutes you will understand how FlagMega streams and caches
weights beyond device memory—covering `mmap` residency, MoE cold-expert staging, device
expert LRU caching, host lookup tables, Hexagon chunk streaming, and the direct SSD/NVMe
gap—and how sampling, MTP, DFlash2, and transactional verify accelerate decoding.

**Prerequisites.** Read [ABI, artifacts, and runtime](04-abi-artifacts-and-runtime.md) and
the [Feature & Backend Support Matrix](../reference/features.md).

```mermaid
flowchart LR
  subgraph Compiler["Compile-Time Offload Planning"]
    C0["Imported IR (Pure nn.moe_route + nn.grouped_matmul)"] --> C1["plan_offload Pass (--offload / --weight-budget-mib)"]
    C1 --> C2["TieredWeightBank + mem.bank_resolve / bank_stage_async / bank_wait"]
    C2 --> C3["Unified nn.grouped_matmul (BankSliceView)"]
  end
  subgraph HAL["Orthogonal HostHal x DeviceHal"]
    H1["HostHal (OS: mmap / madvise / mlock / pread / io_uring)"]
    H2["DeviceHal (Accelerator: pin_host / stream / event / async DMA / optional VMM)"]
  end
  subgraph Mem["Memory & Weight Streaming"]
    M1["rdata mmap Residency"] --> M2["Host-Staged Tables"]
    M1 --> M3["MoE Cold-Expert Stager & LRU Cache"]
    M1 --> M4["Hexagon Chunked rdata + FastRPC"]
    M5["Direct SSD/NVMe Offload (Future Tier)"] -.-> M3
  end
  C3 --> M3
  H1 --> M1
  H1 --> M2
  H2 --> M3
  subgraph Spec["Sampling & Speculative Decode"]
    S1["Sampling (Device Greedy / Host Top-k/p)"]
    S2["MTP Loop (1 <= k <= 5)"] --> S4["Transactional Verify & Rollback"]
    S3["DFlash2 Drafter (SM120 Fast Path)"] --> S4
  end
```

---

## Part I · Memory Offloading & Weight Streaming

<a id="hal-host-device-split"></a>
### 0. Orthogonal `HostHal` × `DeviceHal` Memory Abstraction

**Background & Motivation.** Offloading mixes two orthogonal platform axes: the **host OS**
(Linux / Windows / macOS virtual memory, page cache hints, and block IO) and the
**accelerator driver** (DMA copy streams, pinned host page-table registration, and optional
virtual memory management). Mixing OS `libc` calls and vendor `libcuda` calls directly
inside `runtime/memory/` prevents non-NVIDIA backends from reusing host staging and cold-bank
scheduling.

**Implementation Architecture.**
- **Host axis — `HostHal`** (`src/flagmega/runtime/hal/host/base.py`, `linux.py`):
  - Encapsulates OS-only memory and storage primitives: `map_readonly`, `unmap`,
    `advise_memory` (`WILLNEED`, `RANDOM`, `DONTNEED`, `HUGEPAGE`, `COLLAPSE`,
    `POPULATE_READ`), `lock_pages` (`mlock`), `advise_file` (`posix_fadvise`), `pread`, and
    anonymous huge-page allocation.
  - Shared zero-effort across all accelerator targets running on the same OS (NVIDIA, AMD,
    Ascend, Iluvatar, Enflame, Hexagon, CPU, SpacemiT).
- **Device axis — `DeviceHal`** (`src/flagmega/runtime/hal/base.py`,
  `src/flagmega/runtime/hal/<vendor>/`):
  - Encapsulates accelerator-only memory transfer and residency primitives:
    - **Unified-memory declaration:** `is_unified_memory` (`True` on CPU / SpacemiT / UMA
      targets, turning host registration and H2D DMA into zero-copy no-ops).
    - **Async transfer & sync (required for offloading, ~30 LOC/vendor):**
      `supports_async_offload`, `create_stream`, `create_event`, `record_event`,
      `wait_event`, `synchronize`, `mem_info`, `memcpy_h2d_async`, `memcpy_d2h_async`,
      `memcpy_d2d_async`.
    - **Device-DMA host pinning (required for offloading, ~20 LOC/vendor):** `alloc_pinned`,
      `free_pinned`, `register_host`, `unregister_host`, `host_device_pointer` (returns
      `None` when hardware lacks UVA zero-copy so callers automatically fall back to staged
      H2D copies). Note that OS `HostHal.lock_pages` (`mlock`) is distinct from
      `DeviceHal.register_host` (IOMMU/DMA page-table pinning).
    - **Elastic VMM (optional):** `supports_vmm`, `vmm_granularity`, `vmm_reserve_va`,
      `vmm_create_physical`, `vmm_map`, `vmm_unmap`, `vmm_set_access`, `vmm_release_physical`,
      `vmm_free_va`. Backends returning `supports_vmm = False` gracefully skip tail-borrowing
      and use fixed allocations.
- **Architectural enforcement:** Lint rule `arch/no-direct-driver-in-memory` forbids direct
  `ctypes.CDLL("libcuda...")` or `ctypes.CDLL("libc...")` inside `src/flagmega/runtime/memory/**`;
  all OS syscalls live under `src/flagmega/runtime/hal/host/` and all vendor driver calls
  live under `src/flagmega/runtime/hal/<vendor>/`.

<a id="mmap-residency"></a>
### 1. Zero-Copy Read-Only `rdata` `mmap` Residency

**Background & Motivation.** Packed `rdata` weight images span gigabytes; copying them
into private heap memory duplicates RSS across serving processes and slows cold starts.
Read-only `mmap` lets multiple processes share hot OS page-cache pages directly.

**Implementation Architecture.**
- **Module:** `src/flagmega/runtime/memory/readonly/residency.py` (`_map_readonly_rdata`,
  `_rdata_memory_actions`, `_apply_rdata_memory_policy`, `_copy_rdata_to_anonymous_huge_pages`,
  `_stream_readonly_image`), delegating OS `mmap`/`madvise`/`mlock`/`posix_fadvise` calls to
  `HostHal`.
- **Default path:** Maps verified `rdata` read-only via `HostHal` and wraps it with
  `torch.frombuffer` (zero copy); writes fault instead of corrupting immutable bytes.
- **Per-tensor policy:** Env filters (`FLAGMEGA_RDATA_WILLNEED_TENSORS`,
  `FLAGMEGA_RDATA_MLOCK_TENSORS`, `FLAGMEGA_RDATA_THP_TENSORS`,
  `FLAGMEGA_RDATA_EXCLUDE_TENSORS`, or `FLAGMEGA_RDATA_ANON_THP=1`) invoke `HostHal`
  `advise_memory`, `lock_pages`, or page-aligned anonymous huge-page remaps followed by
  read-only protection and `advise_file(DONTNEED)`. ROCm uses `_stream_readonly_image` with
  a 256 MiB pinned buffer via `DeviceHal` to avoid anonymous-pinning blowup.

**Generalization & Limitations.** **High · Zero-effort** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming). Portable
across all targets sharing a `HostHal` implementation, forbids in-place weight permutation,
and blocks synchronously on OS page faults when pages are cold on disk.

<a id="moe-cold-expert-offload"></a>
### 2. MoE Cold-Expert Host Offloading & Async Pinned Bank Staging

**Background & Motivation.** Sparse MoE checkpoints can exceed single-GPU VRAM while
activating only a fraction of experts per token. Keeping hot experts resident and streaming
cold experts from pinned host RAM unlocks large MoE execution on constrained GPUs.

**Implementation Architecture.**
- **Compile-time, model-agnostic IR design:**
  - **Pure `imported` IR:** Model importers emit standard `nn.moe_route` →
    `nn.grouped_matmul(x, W[E, N, K], expert_ids)` → `nn.moe_combine` with zero offloading
    flags or backend-specific ops.
  - **Compiler-option trigger (`CompileOptions`):** `--offload {none,auto,host}`,
    `--weight-budget-mib <MiB>`, `--expert-profile <path>`, and `--dynamic-expert-slots <N>`.
  - **Generic `plan_offload` pass (inside `plan-layout`):** Compares total weight bytes
    against the effective per-chip budget. When weights fit, the pass is a no-op. When they
    exceed budget, it promotes indexed `[E, ...]` expert weights into a format-agnostic
    `TieredWeightBank` (`src/flagmega/ir/bufferization/memory_pool.py`, deriving aligned slot
    geometry via `BlockFormatTrait` for NVFP4, Q4_0, Q6_K, FP8, BF16, etc.) and rewrites the
    graph with three explicit, hardware-agnostic IR ops (`src/flagmega/ir/ops/mem/`):
    1. `mem.bank_resolve(bank_ref, ids, layer_id)` — resolves `<layer, expert>` hits into
       device slot addresses (optionally updating device CLOCK cache state via
       `effect("read_write", "bank_cache")`) and produces a cold `miss_plan`.
    2. `mem.bank_stage_async(bank_ref, miss_plan, stage_buf)` — launches asynchronous host
       (or future NVMe) staging into `stage_buf` and returns an async completion token,
       exposing explicit overlap windows so the scheduler places `shared_expert` or resident
       compute concurrently between launch and wait.
    3. `mem.bank_wait(token, resident_addrs, stage_buf)` — synchronizes staging completion
       and yields a `BankSliceView` consumed by the **unchanged** `nn.grouped_matmul` op.
  - **Unified bucket & single-stage kernel selection:** In `small_t` (CUDA Graph) buckets,
    `mem.bank_stage_async` lowers to host-sync-free device zero-copy / mapped-ring access; in
    `prefill` (dynamic eager) buckets, it lowers to `DeviceHal` async copy-stream staging
    with cross-layer lookahead. `nn.grouped_matmul` selects its indirect-bank variant via the
    standard single-stage `families/ + <arch>.toml` rules.
- **Runtime orchestration (`DeviceHal`-backed):**
  - **Modules:** `src/flagmega/runtime/offload/stager.py` (`ColdExpertPrefillStager`),
    `src/flagmega/runtime/offload/plan.py`, `lookahead.py`,
    and `admission.py`, backed by `DeviceHal` stream/event/async-DMA primitives
    and `source_bank_storage.py` pinned-host allocations via `DeviceHal`.
  - **Staged banks & overlap:** Allocates multi-bank device staging—preferring 4 banks ×
    `MAX_STAGE_SLOTS=32` and falling back to 2 banks × `STAGE_SLOTS=8` when VRAM is tight—and
    overlaps `DeviceHal.memcpy_h2d_async` on `copy_stream` with resident MMA via
    `cold_copied` / `cold_consumed` events.
  - **Prefill modes & admission:** Sparse staging snapshots cold routes per layer, supports
    copy-ahead (`COPY_AHEAD_MIN_TOKENS=256`, `COPY_AHEAD_EXPERTS=16`), and D2D-promotes hot
    experts when `active_tokens < PREFILL_ADMIT_MAX_TOKENS` (512, max
    `MAX_SPARSE_ADMIT_PER_LAYER=24`). At `LOOKAHEAD_TOKEN_THRESHOLD=8192`, `begin_prefill`
    reads residency once before layer 0 and prefetches chunks across layers without per-layer
    syncs.

**Generalization & Limitations.** **Good · Config / Params** for IR/planning/runtime
(any target whose `DeviceHal` implements `supports_async_offload` + pinned memory reuses the
entire `plan_offload` pass, `mem.bank_*` ops, and `ColdExpertPrefillStager`), and
**Medium · Kernel / HAL** for peak indirect-bank `grouped_matmul` microkernels. Misses remain
PCIe H2D bandwidth bound and require sufficient pinned host RAM; direct `C++ / FTT` expert
bank execution is not yet wired.

<a id="expert-lru-cache"></a>
### 3. Device Expert LRU Cache

**Background & Motivation.** Static hot/cold splits degrade when prompt topics shift. A
device-side cache inside the resident VRAM arena adapts to routing skew without host stalls.

**Implementation Architecture.**
- **Modules:** `src/flagmega/contracts/expert_cache.py` (`MAX_SLOTS=256`,
  `REFERENCE_WORDS=4`, `SLOT_COUNT`, `FIRST_SLOT`, `HAND`, `HITS`, `MISSES`, `COPY_MASK`,
  `REFERENCES`, `CACHE_HEADER=11`) and `src/flagmega/runtime/offload/expert_cache.py`
  (`cache_tables`, `cold_slot_sources`, `TailBorrowController`).
- **Offset-table suffix & CLOCK:** `cache_tables` appends `resident_address` and per-layer
  second-chance CLOCK metadata after the `<layer, expert>` offset prefix, plus host shadow
  copies of dynamic core slots (allocated via `DeviceHal.alloc_pinned`) so evicted victims
  remain recoverable. Exposed in IR via `mem.bank_resolve` with `effect("read_write", "bank_cache")`.
- **VRAM tail borrowing (optional `DeviceHal.supports_vmm`):** `TailBorrowController`
  temporarily lends tail resident slots to prefill scratch or elastic VMM KV pages
  (`borrow_kv_pages`, `return_kv_page`), evicting tail offsets on borrow and restoring
  weights plus CLOCK invariants (`_restore_clock_slots`) via `DeviceHal` async D2D/H2D
  copies. On targets where `DeviceHal.supports_vmm` is `False`, tail borrowing is cleanly
  skipped.

**Generalization & Limitations.** **Medium · Kernel / HAL** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming). Bounded
by compile-time `MAX_SLOTS=256`; CLOCK update kernels and indirect-bank microkernels must
exist for the active target/quant format, with no multi-GPU cache coherence yet.

<a id="host-staged-tables"></a>
### 4. Host-Staged Lookup Tables

**Background & Motivation.** Giant token embeddings, Per-Layer Embedding (PLE) tables, and
N-gram hash tables span gigabytes yet touch only a few rows per token. Staging active rows
from host memory preserves device VRAM for compute weights and KV caches.

**Implementation Architecture.**
- **Modules:** `src/flagmega/runtime/host_staged/decode_entry.py` (`HostStagedDecodeEntry`),
  `src/flagmega/runtime/memory/host_tables/` (`store.py`, `embeddings.py`, `pages.py`),
  `src/flagmega/runtime/memory/host_tables/pages.py` (`HostTablePages`,
  `_HostRowFile`, `_populate_lookup_mapping`), and `src/flagmega/runtime/memory/host_tables/{gguf_tables,gguf_decoding,ngram_hash}.py`
  (`PleGgufHostTable`, `TokenEmbedGgufHostTable`, `ngram_rows`).
- **Page & decode flow:** Verifies `manifest["host_staging"]`, binds `ArtifactHostLookupTable`
  / `ArtifactHostTokenEmbedding` / `ExternalHostTokenEmbedding`, maps shards with
  `MADV_RANDOM` for decode or coalesced `MADV_WILLNEED` / `POSIX_FADV_WILLNEED` for batches
  (optionally locking RAM via `mlock` / `MADV_POPULATE_READ`), decodes FP8/Q8_0/GGUF rows
  on CPU, and uploads active rows via `device_namespace`.

**Generalization & Limitations.** **High · Zero-effort** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming). Works
across GPU, CPU, and Hexagon PLE pipelines, but targets batch-one stateful decode (not
integrated into `ContinuousBatchEngine` or SpacemiT K3) with CPU-side row decode.

<a id="hexagon-chunked-rdata"></a>
### 5. Chunked `rdata` Streaming & FastRPC Offload

**Background & Motivation.** Hexagon DSPs have a ~2.75 GB 32-bit FastRPC mapping space—too
small for a full model part—while synchronous per-part map/unmap adds ~0.3 ms overhead.

**Implementation Architecture.**
- **Modules:** `src/flagmega/compiler/core/codegen/cpp/platforms/hexagon/chunks.py` (`chunks_of`,
  `chunk_table`, `TABLE_MAGIC`, `TABLE_SYMBOL="flagmega_rdata_chunk_table"`,
  `plan_finished_chunks`), `chunk_projection.py` (`attach_hexagon_rdata_chunks`), and
  `src/flagmega/compiler/core/codegen/cpp/ftt/include/ftt/arch/hexagon/memory.h`.
- **Chunk table & projection:** `chunks_of` splits `rdata` at layer boundaries (or
  `max_chunk_bytes`) and standalone weights (`token_embd`, `output_norm`), rewriting refs
  to `ftt_rdata_chunk[k]` launch args. The checksummed `flagmega_rdata_chunk_table`
  (1–4096 chunks) is verified against the manifest by `fmr_manifest_check_library`.
- **Last-reader release:** `plan_finished_chunks` tags each chunk's last consumer with
  `ftt_hexagon_chunk_done(base)`. On DSP, QuRT thread `ftt_window_worker` caps active
  mappings at `window_bytes_max = 2500 MiB`, unmapping finished chunks and pre-mapping the
  next program's chunks via `__wrap_HAP_mmap`.

**Generalization & Limitations.** **Low · Hardware-Bound** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming). Tied to
Hexagon FastRPC memory semantics with compile-time chunk boundaries for sequential DSP runs.

<a id="ssd-offloading"></a>
### 6. Direct SSD / NVMe Async Offloading (Current Gap & Roadmap)

**Background & Motivation.** When weights plus long-context KV caches exceed both VRAM and
host DRAM, inference needs direct async NVMe streaming and SSD KV spillover without OS
page-fault stalls.

**Implementation Architecture (Current Gap & Roadmap).**
- **Current status:** **Not implemented.** Disk-backed access in `readonly/residency.py`
  and `host_tables/pages.py` relies purely on Linux `mmap` page cache plus best-effort
  `MADV_WILLNEED` / `POSIX_FADV_WILLNEED` hints.
- **Why `mmap` is insufficient:** Cold reads stall synchronously on page faults, models
  exceeding host RAM trigger kernel double-buffering and eviction thrashing, there is no
  bounded-depth async completion queue or NVMe-to-GPU DMA bypass, and KV blocks cannot
  spill below VRAM.
- **Required layers:** (1) L0/L5 `O_DIRECT` + `io_uring` (optional GPUDirect Storage) async
  block engine with aligned pinned ring buffers; (2) explicit-fence weight streamer feeding
  `ColdExpertPrefillStager` and `HostTablePages`; (3) SSD KV tier extending
  `PagedKVBlockManager` with non-blocking request pause/swap-in.

**Generalization & Limitations.** **N/A · Unimplemented** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming). Models
larger than host RAM risk `mmap` thrashing and KV caches remain strictly VRAM-resident.

---

## Part II · Sampling & Speculative Decoding

<a id="sampling"></a>
### 7. Configurable Sampling

**Background & Motivation.** Greedy decode avoids PCIe logits copies by staying on device,
while serving also requires seeded temperature, top-k, and top-p sampling.

**Implementation Architecture.**
- **Device greedy path:** `nn.greedy_sample` lowers via `GreedySampleCandidateProvider` to
  `distributed_argmax` (and `sm120` `two_pass`) device kernels, transferring only token IDs.
- **Host sampling path:** `src/flagmega/serving/core/sampling.py` defines validated
  `SamplingConfig(temperature, top_k, top_p, seed)` and `sample_logits(logits, config,
  generator=...)`—taking `argmax` at `temperature == 0`, otherwise applying temperature
  scaling, top-k cutoff, `top_p` nucleus masking, and seeded `torch.multinomial` across
  `ContinuousBatchEngine`, `hexagon_backend`, and `backend_requests`.

**Generalization & Limitations.** **High · Zero-effort** in the
[feature matrix](../reference/features.md#6-speculative-decoding--sampling). Non-greedy
sampling incurs logits D2H overhead; beam search, grammar constraints, and on-device
repetition/presence penalties are not yet implemented.

<a id="mtp-speculative"></a>
### 8. MTP — Multi-Token Prediction Speculative Decoding

**Background & Motivation.** Batch-one decode is memory-bandwidth bound; verifying `k + 1`
tokens in one pass amortizes weight reads across multiple accepted tokens.

**Implementation Architecture.**
- **Module:** `src/flagmega/serving/speculative/step.py` (`SpeculativeStep`,
  `longest_greedy_prefix`, `speculative_step`).
- **Protocol:** Enforces `1 <= k <= 5` and `target.supports_batched_prefix_commit`
  (rejecting decode-1 loops). Calls `draft.propose(pending_token, k)`, runs one batched
  `target.verify_many((pending_token, *candidates))` returning `k + 1` greedy outputs,
  accepts `longest_greedy_prefix(candidates, greedy)` plus 1 bonus/correction token, and
  commits in order: `proposal.prepare_commit` → `verification.commit_rows(accepted + 1)` →
  `proposal.commit()` with `finally` cleanup.

**Generalization & Limitations.** **Good · Config / Params** in the
[feature matrix](../reference/features.md#6-speculative-decoding--sampling). Portable to
any backend with a multi-token verify bucket, but restricted to `1 <= k <= 5`, greedy
prefix acceptance only, and batch-one flows outside `ContinuousBatchEngine`.

<a id="dflash2-drafter"></a>
### 9. DFlash2 Speculative Drafter

**Background & Motivation.** A lightweight neural block drafter conditioned on target
hidden taps achieves higher multi-token acceptance than simple heads at a fraction of target
decode latency.

**Implementation Architecture.**
- **Compiler & Artifact Pipeline (target- and model-agnostic):**
  - **Importer:** `src/flagmega/compiler/models/dflash2/` (`DFlash2Config`, `DFlash2Importer`,
    `blocks.py`, `quantize.py`) parses any `DFlash2DraftModel` checkpoint (dense BF16 or
    group-32 `q8_0` quantized) into two verified High-Level IR modules (`commit` and `draft`)
    using standard FlagMega ops (`nn.rms_norm`, `math.matmul`, `nn.dynamic_conv`,
    `nn.rotary_embedding`, `nn.scaled_dot_product_attention` with dynamic `prefix_tokens`,
    `math.silu`, `tensors.*`).
  - **Target-specialized microkernel selection:** On `nvidia-sm120`, the compiler scheduler
    automatically selects `dynamic_conv/sm120_fast`, `sdpa/sm120_flash` (small-block prefix
    attention), and `quantized_matmul/sm120_q8_mma`; on other targets (`nvidia-sm90`,
    `amd-gfx1201`, etc.), it selects portable Triton kernels (`dynamic_conv/portable`,
    `sdpa/portable`, `quantized_matmul/portable`) with zero code changes.
  - **Serving & Packaging:** `src/flagmega/serving/speculative/` (`drafter_protocol.py`,
    `vocab_map.py`, `compiled_drafter.py`, `dflash2_speculative.py`) provides parameterized
    `VocabShortlist`, portable `candidate_selector_walk_torch`, and `DeviceHal`-synchronized
    `CompiledDFlash2DrafterRuntime`. `src/flagmega/artifacts/speculative/dflash2.py` bundles compiled
    `commit/` + `draft/` sub-artifacts for any Triton target.

**Generalization & Limitations.** **Good · Config / Params** in the
[feature matrix](../reference/features.md#6-speculative-decoding--sampling). The entire
DFlash2 path compiles through FlagMega's standard IR/codegen pipeline with zero model or
hardware hardcoding; batch-one speculative sessions only.

<a id="transactional-verify"></a>
### 10. Transactional Speculative Verify & Rollback

**Background & Motivation.** Hybrid attention + GDN/convolution + PLE models mutate
recurrent state per token; truncating KV `seq_lens` alone corrupts state on rejected drafts.

**Implementation Architecture.**
- **Modules:** `src/flagmega/runtime/host_staged/verify_transaction.py` (`VerifyTransaction`)
  and `src/flagmega/runtime/host_staged/verify.py` (`HostStagedVerify`).
- **Atomic multi-state commit:** Holds reusable per-width buffers (`outputs`, `logits`,
  `packed_q8_staging`, `seeds`, `next_tokens_8`), `taps_ready`/`committed` events, and
  `commit_stream`. `verify_into` records per-row traces without advancing live pointers;
  `commit_verify(n_keep, ...)` runs `verify_commit_fused_960cta` on `commit_stream` to
  commit Paged KV, DSA index caches, PLE history, and GDN recurrent/conv state (with
  optional `lazy_gdn` flush). `_require_committed` blocks advancing with an uncommitted prefix.
- **Graph fast path vs fallback:** `VerifyTransaction` routes events, streams, graph capture
  (`graph_cls`/`graph_ctx`), and executable graph instantiation (`instantiate_graph`) through
  `DeviceHal`. Backends providing graph capture (e.g. NVIDIA via
  `cuda_async_submit().instantiate(graph)` when `FLAGMEGA_DISABLE_CUDA_GRAPH != "1"`) replay
  captured graphs guarded by stream, mode, and tensor `(data_ptr, shape, dtype, stride)`;
  backends without graph capture fall back to eager `launch()`.

**Generalization & Limitations.** **Good · Config / Params** in the
[feature matrix](../reference/features.md#6-speculative-decoding--sampling). The commit
contract, HAL stream/event plumbing, and eager path work across backends (including Hexagon
shadow-state verify), while graph-captured replay activates automatically on any `DeviceHal`
that implements `graph_cls`/`graph_ctx`/`instantiate_graph`.

---

## Related Documentation

- [Feature & Backend Support Matrix](../reference/features.md) — per-backend ratings and regression tests.
- [ABI, Self-Verifying v2 Artifacts & Runtime Isolation](04-abi-artifacts-and-runtime.md) — package ABI and runtime lifecycle.
- [Hexagon deployment guide](../guides/hexagon.md) — FastRPC chunked `rdata` integration on Qualcomm DSPs.
