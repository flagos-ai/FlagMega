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
  subgraph Mem["Memory & Weight Streaming"]
    M1["rdata mmap Residency"] --> M2["Host-Staged Tables"]
    M1 --> M3["MoE Cold-Expert Stager & LRU Cache"]
    M1 --> M4["Hexagon Chunked rdata + FastRPC"]
    M5["Direct SSD/NVMe Offload (Gap)"] -.-> M3
  end
  subgraph Spec["Sampling & Speculative Decode"]
    S1["Sampling (Device Greedy / Host Top-k/p)"]
    S2["MTP Loop (1 <= k <= 5)"] --> S4["Transactional Verify & Rollback"]
    S3["DFlash2 Drafter (SM120 Fast Path)"] --> S4
  end
```

---

## Part I · Memory Offloading & Weight Streaming

<a id="mmap-residency"></a>
### 1. Zero-Copy Read-Only `rdata` `mmap` Residency

**Background & Motivation.** Packed `rdata` weight images span gigabytes; copying them
into private heap memory duplicates RSS across serving processes and slows cold starts.
Read-only `mmap` lets multiple processes share hot OS page-cache pages directly.

**Implementation Architecture.**
- **Module:** `src/flagmega/runtime/memory/readonly_residency.py` (`_map_readonly_rdata`,
  `_rdata_memory_actions`, `_apply_rdata_memory_policy`, `_copy_rdata_to_anonymous_huge_pages`,
  `_stream_readonly_image`).
- **Default path:** Maps verified `rdata` with `mmap.ACCESS_READ` and wraps it via
  `torch.frombuffer` (zero copy); writes fault instead of corrupting immutable bytes.
- **Per-tensor policy:** Env filters (`FLAGMEGA_RDATA_WILLNEED_TENSORS`,
  `FLAGMEGA_RDATA_MLOCK_TENSORS`, `FLAGMEGA_RDATA_THP_TENSORS`,
  `FLAGMEGA_RDATA_EXCLUDE_TENSORS`, or `FLAGMEGA_RDATA_ANON_THP=1`) invoke Linux `libc.so.6`
  `MADV_WILLNEED` (3), `mlock`, or page-aligned `MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED`
  + `MADV_HUGEPAGE` (14) remaps followed by `PROT_READ` and `POSIX_FADV_DONTNEED`. ROCm
  uses `_stream_readonly_image` with a 256 MiB pinned buffer to avoid anonymous-pinning blowup.

**Generalization & Limitations.** **High · Zero-effort** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming). Portable
across Linux hosts, but relies on Linux `libc.so.6` `madvise` ABI, forbids in-place weight
permutation, and blocks synchronously on OS page faults when pages are cold on disk.

<a id="moe-cold-expert-offload"></a>
### 2. MoE Cold-Expert Host Offloading & Async Pinned Bank Staging

**Background & Motivation.** Sparse MoE checkpoints can exceed single-GPU VRAM while
activating only a fraction of experts per token. Keeping hot experts resident and streaming
cold experts from pinned host RAM unlocks large MoE execution on constrained GPUs.

**Implementation Architecture.**
- **Modules:** `src/flagmega/runtime/memory/host_offload.py` (`ColdExpertPrefillStager`),
  `src/flagmega/runtime/memory/offload/host_offload_plan.py`, `host_offload_lookahead.py`,
  and `host_offload_admission.py`.
- **Staged banks & overlap:** Allocates multi-bank device staging—preferring 4 banks ×
  `MAX_STAGE_SLOTS=32` and falling back to 2 banks × `STAGE_SLOTS=8` when VRAM is tight—and
  overlaps `cuMemcpyHtoDAsync_v2` on `copy_stream` with resident MMA via `cold_copied` /
  `cold_consumed` CUDA events.
- **Prefill modes & gate:** Sparse staging snapshots cold routes per layer, supports
  copy-ahead (`COPY_AHEAD_MIN_TOKENS=256`, `COPY_AHEAD_EXPERTS=16`), and D2D-promotes hot
  experts when `active_tokens < PREFILL_ADMIT_MAX_TOKENS` (512, max
  `MAX_SPARSE_ADMIT_PER_LAYER=24`). At `LOOKAHEAD_TOKEN_THRESHOLD=8192`, `begin_prefill`
  reads residency once before layer 0 and prefetches chunks across layers without per-layer
  syncs. Gated by `supports_expert_bank(target)`.

**Generalization & Limitations.** **Medium · Kernel / HAL** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming).
`TritonCodegenBackend.supports_expert_bank` enables only `nvidia-sm120` NVFP4
(`CppCodegenBackend` returns `False`). Misses are PCIe H2D bound and need pinned host RAM.

<a id="expert-lru-cache"></a>
### 3. Device Expert LRU Cache

**Background & Motivation.** Static hot/cold splits degrade when prompt topics shift. A
device-side cache inside the resident VRAM arena adapts to routing skew without host stalls.

**Implementation Architecture.**
- **Modules:** `src/flagmega/contracts/expert_cache.py` (`MAX_SLOTS=256`,
  `REFERENCE_WORDS=4`, `SLOT_COUNT`, `FIRST_SLOT`, `HAND`, `HITS`, `MISSES`, `COPY_MASK`,
  `REFERENCES`, `CACHE_HEADER=11`) and `src/flagmega/runtime/memory/expert_cache.py`
  (`cache_tables`, `cold_slot_sources`, `TailBorrowController`).
- **Offset-table suffix & CLOCK:** `cache_tables` appends `resident_address` and per-layer
  second-chance CLOCK metadata after the `<layer, expert>` offset prefix, plus host shadow
  copies of dynamic core slots so evicted victims remain recoverable in the pinned arena.
- **VRAM tail borrowing:** `TailBorrowController` temporarily lends tail resident slots to
  prefill scratch or 2 MiB VMM KV pages (`borrow_kv_pages`, `return_kv_page`), evicting
  tail offsets on borrow and restoring weights plus CLOCK invariants (`_restore_clock_slots`).

**Generalization & Limitations.** **Medium · Kernel / HAL** in the
[feature matrix](../reference/features.md#5-memory-offloading--weight-streaming). Bounded
by compile-time `MAX_SLOTS=256`, restricted to single-GPU `nvidia-sm120` Triton NVFP4, with
no multi-GPU cache coherence or non-NVFP4 weight support.

<a id="host-staged-tables"></a>
### 4. Host-Staged Lookup Tables

**Background & Motivation.** Giant token embeddings, Per-Layer Embedding (PLE) tables, and
N-gram hash tables span gigabytes yet touch only a few rows per token. Staging active rows
from host memory preserves device VRAM for compute weights and KV caches.

**Implementation Architecture.**
- **Modules:** `src/flagmega/runtime/memory/host_staging.py` (`HostStagedDecodeEntry`),
  `src/flagmega/runtime/memory/host_tables/host_table_pages.py` (`HostTablePages`,
  `_HostRowFile`, `_populate_lookup_mapping`), and `src/flagmega/runtime/ple_gguf.py`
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
- **Modules:** `src/flagmega/codegen/cpp/platforms/hexagon/chunks.py` (`chunks_of`,
  `chunk_table`, `TABLE_MAGIC`, `TABLE_SYMBOL="flagmega_rdata_chunk_table"`,
  `plan_finished_chunks`), `chunk_projection.py` (`attach_hexagon_rdata_chunks`), and
  `src/flagmega/codegen/cpp/ftt/include/ftt/arch/hexagon/memory.h`.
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
- **Current status:** **Not implemented.** Disk-backed access in `readonly_residency.py`
  and `host_table_pages.py` relies purely on Linux `mmap` page cache plus best-effort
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
- **Host sampling path:** `src/flagmega/serving/sampling.py` defines validated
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
- **Module:** `src/flagmega/runtime/programs/speculative.py` (`SpeculativeStep`,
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
- **Modules:** `src/flagmega/runtime/programs/dflash2_drafter.py` (`DFlash2DrafterRuntime`),
  `dflash2_speculative.py` (`DFlash2SpeculativeSession`), and
  `src/flagmega/runtime/programs/speculative_draft/` (`dflash2_context.py`,
  `dflash2_execution.py`, `dflash2_vocabulary.py`, `dflash2_weights.py`).
- **Model & fast path:** Consumes 5 target taps (`TAP_LAYERS=(19, 23, 27, 31, 35)`,
  `HIDDEN=2048`), keeps an FP16 ring KV cache (`CAPACITY=2112`) and `DFlash2VocabMap`
  (`BASE_ROWS=24000` + `CONTEXT_ROWS=1024` FIFO ring, `HEAD_ROWS=25088` INT8 head), runs
  dynamic conv2 + group-32 INT8 GEMMs (`gemm_m8`, `gemm_bf16_m8`, optional PDL) +
  `swa_gqa_attn_b8` + `candidate_selector_walk` inside a `CUDAGraph` to emit 7 draft tokens
  and confidences. `DFlash2SpeculativeSession` adds adaptive windowing (`DraftPolicy`),
  async host anchor staging, and deferred target commit (`FLAGMEGA_DFLASH2_DEFER_COMMIT=1`).

**Generalization & Limitations.** **Medium · Kernel / HAL** in the
[feature matrix](../reference/features.md#6-speculative-decoding--sampling).
`DFlash2DrafterRuntime.load` enforces compute capability `(12, 0)` (`nvidia-sm120`), SM120
JIT kernels, `CUDAGraph`, and DFlash2 checkpoints in batch-one mode.

<a id="transactional-verify"></a>
### 10. Transactional Speculative Verify & Rollback

**Background & Motivation.** Hybrid attention + GDN/convolution + PLE models mutate
recurrent state per token; truncating KV `seq_lens` alone corrupts state on rejected drafts.

**Implementation Architecture.**
- **Modules:** `src/flagmega/runtime/programs/verify_transaction.py` (`VerifyTransaction`)
  and `src/flagmega/runtime/programs/execution/host_bucket_verify.py` (`HostBucketVerify`).
- **Atomic multi-state commit:** Holds reusable per-width buffers (`outputs`, `logits`,
  `packed_q8_staging`, `seeds`, `next_tokens_8`), `taps_ready`/`committed` events, and
  `commit_stream`. `verify_into` records per-row traces without advancing live pointers;
  `commit_verify(n_keep, ...)` runs `verify_commit_fused_960cta` on `commit_stream` to
  commit Paged KV, DSA index caches, PLE history, and GDN recurrent/conv state (with
  optional `lazy_gdn` flush). `_require_committed` blocks advancing with an uncommitted prefix.
- **Graph fast path vs fallback:** On CUDA (`FLAGMEGA_DISABLE_CUDA_GRAPH != "1"`),
  `VerifyTransaction.replay` captures `torch.cuda.CUDAGraph(keep_graph=True)` via
  `cuda_async_submit().instantiate(graph)` guarded by stream, mode, and tensor
  `(data_ptr, shape, dtype, stride)`; non-CUDA or disabled-graph paths run eager `launch()`.

**Generalization & Limitations.** **Good · Config / Params** in the
[feature matrix](../reference/features.md#6-speculative-decoding--sampling). The commit
contract and eager path work across backends (including Hexagon shadow-state verify), while
the `CUDAGraph(keep_graph=True)` fast path requires CUDA and stable buffer addresses.

---

## Related Documentation

- [Feature & Backend Support Matrix](../reference/features.md) — per-backend ratings and regression tests.
- [ABI, Self-Verifying v2 Artifacts & Runtime Isolation](04-abi-artifacts-and-runtime.md) — package ABI and runtime lifecycle.
- [Hexagon deployment guide](../guides/hexagon.md) — FastRPC chunked `rdata` integration on Qualcomm DSPs.
