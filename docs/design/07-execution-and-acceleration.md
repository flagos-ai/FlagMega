# Execution, Launch & Hardware Acceleration

> 中文版：[`07-execution-and-acceleration.zh-CN.md`](07-execution-and-acceleration.zh-CN.md)

**Outcome and time.** In 15 minutes you will understand how FlagMega lowers, admits, launches, captures, accelerates, profiles, and packages compiled artifacts across GPUs, NPUs, GCUs, DSPs, CPUs, and bare-metal RISC-V MCUs.

**Prerequisites.** Read the [design hub](index.md), [Targets & Codegen](03-targets-and-codegen.md), and [ABI, Artifacts & Runtime](04-abi-artifacts-and-runtime.md). For per-backend availability matrices and regression test paths, see the [Feature & Backend Support Matrix](../reference/features.md).

```mermaid
flowchart LR
  IR["L3/L4 · Lowered TIR & Program Plan"] --> OPT["Compile-Time Contracts\ncooperative_grid · PDL · TMA · Prefetch · Profiling"]
  OPT --> ABI["L2/L4 · Typed Package ABI & Artifacts\nTriton/TLE · C++/FTT · ELF64/bFLT"]
  ABI --> HAL["L5 · DeviceHal Admission\nResidency · ProgramDAG · Carveout · Tensor Maps"]
  HAL --> EXEC["L5 · Device Execution & Capture\nCooperative / DAG Launch · Graph Replay · Traces"]
```

| Section | Feature | Primary Compile-Time Modules | Primary Runtime / HAL Modules | Rating |
| --- | --- | --- | --- | --- |
| [§1](#cooperative-grid) | Persistent Megakernel & Cooperative Grid | `compiler/core/codegen/triton/lowering.py`, `program_emitter.py`, `compiler/core/codegen/cpp/programs.py` | `runtime/backends/triton/prepared_resources.py`, `hal/{nvidia,amd,iluvatar,enflame}/hal.py` | Good · Config / Params |
| [§2](#program-dag) | Multi-Program DAG & Concurrent Partitioning | `ir/schemas/program_order.py`, `compiler/core/codegen/cpp/programs.py` | `runtime/programs/program_dag.py`, `hal/nvidia/function_config.py`, `pipelines/hexagon/part.py` | Good · Config / Params |
| [§3](#pdl) | PDL — Programmatic Dependent Launch | `compiler/core/codegen/triton/programs/structured/pdl.py`, `abi/programs/launch.py` | `runtime/hal/nvidia/hal.py`, `runtime/hal/nvidia/direct_cubin.py` | Low · Hardware-Bound |
| [§4](#device-graph-capture) | Device Graph Capture & Replay | `abi/package/runtime_binding.py` | `runtime/programs/execution/call_graph_capture_impl.py`, `runtime/hal/` | Good · Config / Params |
| [§5](#tma-tensor-map) | Hardware Tensor Map / TMA Async Copy | `compiler/core/codegen/triton/families/layout/tensor_map.py`, `dense_descriptors.py` | `runtime/core/tensor_descriptor.py`, `runtime/hal/nvidia/tensor_map.py` | Low · Hardware-Bound |
| [§6](#matrix-engines) | Warp-Specialized & Hardware MMA Engines | `compiler/targets/<vendor>/`, `compiler/core/codegen/triton/families/selection/loader.py` | Target-selected Triton/TLE & C++/FTT microkernels | Medium · Kernel / HAL |
| [§7](#l2-prefetch) | L2 Weight Prefetch | `compiler/core/codegen/triton/layout/platforms/amd/prefetch.py`, `launch_helpers.py.jinja` | Inline PTX `prefetch.global.L2` / RDNA `s_prefetch_data` | Medium · Kernel / HAL |
| [§8](#operator-profiling) | Operator Profiling & Typed Graph Trace | `compiler/core/codegen/backend_options.py`, `compiler/core/codegen/cpp/operator_profile.py` | `runtime/profiling/{operator_profile,diagnostic_resources,graph_trace}.py` | Good · Config / Params |
| [§9](#embedded-packaging) | Embedded / Bare-Metal Packaging | `compiler/core/codegen/cpp/platforms/spacemit/k3/`, `espressif/esp32p4/` | Standalone K3 ELF64+SPERT & ESP32-P4 `bFLT` C runners | Low · Hardware-Bound |

---

<a id="cooperative-grid"></a>
## 1. Persistent Megakernel & Cooperative Grid Launch

### Background & Motivation
Autoregressive decode is latency-bound and dominated by kernel-launch overhead and off-chip activation traffic between layers. Fusing an entire transformer block or model into a persistent megakernel eliminates inter-op launch latency and keeps hot activations on-chip, provided every CTA in the grid is concurrently resident so grid-wide barriers cannot deadlock.

### Implementation Architecture
- **Compile-time contract.** `compiler/core/codegen/triton/lowering.py` sets `cooperative_grid` whenever a distributed grid or any kernel requiring `cooperative_grid` / `grid_sync` is present, and `abi/package/package_descriptor.py` persists the strict boolean in `PackageDescriptor`. `compiler/core/codegen/triton/program_emitter.py` verifies `hardware.supports("cooperative_grid")` for `persistent_megakernel` programs and emits `launch_cooperative_grid=True`; `compiler/core/codegen/cpp/programs.py` tracks `internal_grid_barriers` and `grid_sync` to require cooperative admission or `grid-barrier-counters/v1` scratch.
- **Runtime admission & launch.** `runtime/backends/triton/prepared_resources.py` and `runtime/backends/triton/prepared.py` enforce occupancy before execution and propagate `launch_cooperative_grid` (or `not admission.ordinary_launch` on RDNA) to `runtime/backends/triton/triton_submission.py` and `runtime/backends/cpp/runtime.py` (`cuda-occupancy-cooperative/v1`).
- **Platform residency paths:**
  - **NVIDIA:** Uses CUDA cooperative launch with `--minnctapersm` occupancy bounds (`runtime/hal/nvidia/hal.py`) and pre-launch resource validation on C++ artifacts.
  - **AMD RDNA3/RDNA4 (`gfx11`/`gfx12`):** `runtime/hal/amd/hal.py` (`rdna_resident_launch`) keeps HIP cooperative launch whenever `blocks <= hip_blocks * wgps`. Because HIP budgets 64 KiB LDS per "multiprocessor" while counting WGPs that physically hold `RDNA_LDS_BYTES_PER_WGP` (128 KiB), setting `FLAGMEGA_RDNA_RESIDENT_LAUNCH=1` declares device exclusivity so the runtime proves co-residency via `min(register_blocks, 128 KiB // shared)` per WGP and launches an ordinary resident grid with pre-zeroed barrier scratch.
  - **Iluvatar COREX (`bi-v150`/`mr100`):** `runtime/hal/iluvatar/hal.py` sets `cooperative_launch_admission=False`, defaults `CUDA_MODULE_LOADING=0` to avoid lazy-load barrier faults, and caps grid-sync launches to `available_sm_count` (1 CTA/SM) using a software grid barrier.
  - **Enflame GCU400:** `runtime/hal/enflame/hal.py` queries `_enflame_sip_count` (24 full / 12 cut-down SIPs) and rejects cooperative grids whose total CTA count exceeds usable SIPs.
  - **Hexagon / CPU:** Emulated via logical 1-participant DSP + HVX worker-pool sync and host worker barriers.

### Generalization & Limitations
- **Generalization:** Rated **Good · Config / Params** in [Features §4](../reference/features.md#4-execution-launch--hardware-acceleration) — any backend declaring `cooperative_grid`/`grid_sync` and implementing HAL residency admission can reuse the IR and ABI flow.
- **Limitations:** Exceeding concurrent SM/WGP/SIP residency fails hard at prepare time with no automatic split-kernel fallback; `ascend-910`, `spacemit-k3`, and `espressif-esp32p4` do not support cooperative grids.

---

<a id="program-dag"></a>
## 2. Multi-Program DAG & Concurrent Kernel Partitioning

### Background & Motivation
Not every workload fits cleanly into a single homogeneous megakernel. Multi-program partitioning splits a model step into a typed dependency DAG of specialized programs—allowing distinct register budgets, shared-memory footprints, or concurrent stream execution across independent branches while preserving deterministic ordering.

### Implementation Architecture
- **Compile-time DAG & C++ manifests.** `ir/schemas/program_order.py` (`program_ancestors`) encodes explicit inter-program dependencies and `stream_index` lanes. On C++ targets, `compiler/core/codegen/cpp/programs.py` (`describe_cpp_programs`) emits `cpp_programs` manifests under `cuda-program-resources/v3` with per-program scratch and counter-epoch plans verified by `runtime/backends/cpp/cpp_programs.py`.
- **Runtime admission & dispatch.** `runtime/backends/triton/triton_preparation.py` instantiates `ProgramDAG` (`runtime/programs/program_dag.py`), which calls `active_hal.verify_joint_dag_device(device, target)` and `verify_joint_resources(...)`. Using `maximum_antichain_weight` (`runtime/programs/program_resources.py`), it bounds peak simultaneous registers, shared memory (rounded to 256 B plus 1 KiB CTA overhead), threads, and blocks across all dependency/stream antichains. At launch, `_verify_external_aliases` rejects undeclared overlapping writable tensor spans before dispatching serially on the caller stream or across dedicated streams synchronized via lightweight device events.
- **Shared carveout & platform specialization:**
  - **NVIDIA:** `NvidiaDeviceHal.configure_joint_shared_carveout` (`runtime/hal/nvidia/function_config.py`) computes the ceiling percentage of physical shared capacity required by the joint frontier and applies `_PREFERRED_SHARED_MEMORY_CARVEOUT` via `cuFuncSetAttribute` to every DAG kernel so mixed cache preferences cannot insert hidden device synchronizations.
  - **Enflame:** `EnflameDeviceHal.verify_joint_dag_device` admits GCU400 concurrent DAGs with `max_threads_per_sm=8`, `max_blocks_per_sm=2`, and `joint_warpgroup_warps=1`.
  - **Hexagon:** Uses `HexagonPart` (`runtime/pipelines/hexagon/part.py`) and `sessions.py` to dispatch partitioned DSP pipeline parts across FastRPC buffers.

### Generalization & Limitations
- **Generalization:** Sequential multi-program DAGs are portable across targets; concurrent joint residency is rated **Good · Config / Params** ([Features §4](../reference/features.md#4-execution-launch--hardware-acceleration)), requiring `verify_joint_dag_device` and optional carveout hooks on `DeviceHal`.
- **Limitations:** `BaseDeviceHal.verify_joint_dag_device` rejects AMD, Ascend, and Iluvatar for concurrent joint DAGs; NVIDIA joint residency with grid-wide sync requires 4-warp-group granularity; partitioning is static at compile time and binds a `ProgramDAG` instance to its first caller stream.

---

<a id="pdl"></a>
## 3. PDL — Programmatic Dependent Launch

### Background & Motivation
When consecutive kernels run sequentially on a single stream, launching the consumer only after the producer fully exits leaves tail SMs idle during producer drain. Hopper and Blackwell expose Programmatic Dependent Launch (PDL), letting the driver start dependent CTAs early while kernel code explicitly gates memory consumption with `griddepcontrol.wait` and releases dependents via `griddepcontrol.launch_dependents`.

### Implementation Architecture
- **Compile-time pass.** After stream routing and program rewrites settle, `enable_bounded_pdl` in `compiler/core/codegen/triton/programs/structured/pdl.py` computes eligible sequential entries via `pdl_ordered_entries` (`abi/programs/contracts.py`). It excludes programs carrying `pipeline_schedule`, `native_phase`, or `cold_stage_phase`, marks eligible programs and launches with `launch_pdl=True`, and sets `handles_pdl=True` on single-call programs (including selected verification, compact projection, router-logit, and shared-stream `stream_index == 2` entries) that emit explicit PTX wait/release barriers (`compiler/core/codegen/triton/entrypoints/platforms/nvidia/launch_helpers.py.jinja`).
- **ABI & runtime validation.** `abi/programs/launch.py`, `abi/programs/validation.py`, and `NvidiaDeviceHal.compilation_options` (`runtime/hal/nvidia/hal.py`) enforce that `launch_pdl` is a strict `bool`, the target exposes `supports_pdl`, and `launch_pdl` is never combined with `requires_grid_wide_sync`. `compiler/core/codegen/triton/program_emitter.py` and `runtime/hal/nvidia/direct_cubin.py` forward the flag into FlagTree/CUDA compilation and launch attributes.

### Generalization & Limitations
- **Generalization:** Rated **Low · Hardware-Bound** ([Features §4](../reference/features.md#4-execution-launch--hardware-acceleration)). Only NVIDIA `sm90` and `sm120` Triton artifacts support PDL.
- **Limitations:** Strictly mutually exclusive with grid-wide synchronization; unavailable on `nvidia-sm89` and all non-NVIDIA backends; silently inactive if the installed FlagTree `CUDAOptions` lacks `launch_pdl`.

---

<a id="device-graph-capture"></a>
## 4. Device Graph Capture & Replay

### Background & Motivation
Even with fused kernels or multi-program DAGs, Python host dispatch, dynamic descriptor packing, and per-step launch API calls add tens of microseconds per decode token. Capturing a prepared step into a device graph turns host submission into a single low-overhead replay call.

### Implementation Architecture
- **Capture engine & caching.** `CallGraphCapture` (`runtime/programs/execution/call_graph_capture_impl.py`) manages graph keys (`_bank_graph_key` combining stream, tensor pointers, and active `_runtime_dim_names`), warmup-then-capture lifecycle, and LRU eviction (capacity `max(8, 2 * (hi - lo + 1))`). The first call for a key runs eagerly and records the key; the second captures via the unified `DeviceHal` (`runtime/hal/`) graph primitives (optionally split into `pre_graph`/`post_graph` via `_bank_graph_split_plan` for expert-bank steps) and replays thereafter. `FLAGMEGA_DISABLE_DEVICE_GRAPH=1` (or legacy `FLAGMEGA_DISABLE_CUDA_GRAPH=1`) disables capture globally. For transactional speculative verification, single-graph captures pass `keep_graph=True` and borrow an instantiated native executable via `_prebound_native_verify_graph`.
- **Unified HAL abstraction.** `DeviceHal` (`runtime/hal/base.py` and `runtime/hal/__init__.py`) is the single source of truth for PyTorch device extension setup, streams/events/synchronization, and graph capture primitives, declaring `device_type`, `stream_attr`, and `graph_class_name` (`AscendDeviceHal -> NPUGraph`, `EnflameDeviceHal -> GCUGraph`, default `CUDAGraph`) alongside `graph_cls`, `graph_ctx`, `is_capturing`, and `supports_triton_step_graph(device)` (currently `True` only in `NvidiaDeviceHal`), shared directly by `CallGraphCapture`, `runtime/host_staged/staged_graphs.py`, `staged_launch.py`, and `serving/backends/setup.py`.
- **C++ fixed-stream capture.** `CppCallGraphRuntime._can_capture_backend` (`runtime/backends/cpp/runtime.py`) permits step-graph capture only when `_fixed_graph_stream` is bound and `_runtime_dim_names`, `cpp_programs`, and `operator_profile` are all absent. Multi-program C++ counter-epoch plans instead require explicit `capture_cpp_programs` (`runtime/backends/cpp/cpp_counter_epoch.py`).

### Generalization & Limitations
- **Generalization:** Rated **Good · Config / Params** ([Features §4](../reference/features.md#4-execution-launch--hardware-acceleration)) — `CallGraphCapture` runs fully over the unified `DeviceHal` graph abstraction (`CUDAGraph`, `NPUGraph`, `GCUGraph`); enabling a backend only requires validating driver capture compatibility and flipping `supports_triton_step_graph` on its HAL.
- **Limitations:** Replay requires stable tensor data pointers (address shifts trigger re-capture); C++ capture is disabled for dynamic runtime dims, `operator_profile`, and unmanaged `cpp_programs`; synchronous CPU/Hexagon/MCU targets have no device graph API; non-NVIDIA HALs remain gated on `supports_triton_step_graph=False` pending hardware validation.

---

<a id="tma-tensor-map"></a>
## 5. Hardware Tensor Map / TMA Async Copy

### Background & Motivation
Hopper and Blackwell Tensor Memory Accelerator (TMA) engines move multidimensional weight tiles asynchronously from global memory to shared memory with hardware bounds checking, swizzling, and L2 promotion, freeing warp threads from address arithmetic and scalar load issuance.

### Implementation Architecture
- **Compile-time layout & kernel emission.** `compiler/core/codegen/triton/families/layout/tensor_map.py` (`packed_distributed_tensor_map_table_request`, `packed_affine_tensor_map_table_request`, `packed_owner_prefix_tensor_map_table_request`) and `compiler/core/codegen/triton/families/bindings/matmul/dense_descriptors.py` emit typed tensor-map table requests. Kernel templates issue `tle.gpu.tensor_map_fenceproxy_acquire` and `tle.gpu.reinterpret_tensor_map` to consume device-resident descriptor tables.
- **Runtime 128-byte descriptor encoding.** `runtime/core/tensor_descriptor.py` enforces 128-byte entry sizing and 128-byte device buffer alignment (`tensor_map_alignment_bytes = 128`) and delegates encoding via `DeviceHal.encode_tensor_map_descriptor` (`NvidiaDeviceHal` → `runtime/hal/nvidia/tensor_map.py`). `encode_tma_descriptor_for_driver` uses FlagTree's byte-returning `encode_tma_descriptor` when exposed, or falls back (for drivers exposing only opaque `fill_tma_descriptor`) to `encode_tma_descriptor`, which calls `libcuda.so.1`'s `cuTensorMapEncodeTiled` directly via `ctypes`. It validates 1D–5D ranks, reverses Python's slowest-to-fastest extents and box shapes into CUDA's fastest-to-slowest order, derives byte strides, sets `_L2_PROMOTION_128B` and `_INTERLEAVE_NONE`, and returns an aligned 128-byte payload.

### Generalization & Limitations
- **Generalization:** Rated **Low · Hardware-Bound** ([Features §4](../reference/features.md#4-execution-launch--hardware-acceleration)). Only NVIDIA `sm90` and `sm120` materialize hardware TMA descriptors.
- **Limitations:** Tile dimensions, base addresses, and strides must satisfy hardware TMA alignment constraints; `sm89` and non-NVIDIA targets lack TMA hardware (note that Iluvatar and CPU base capability models declare a `tma` feature flag without a corresponding driver encoder).

---

<a id="matrix-engines"></a>
## 6. Warp-Specialized & Hardware MMA / Matrix Engines

### Background & Motivation
Peak GEMM/GEMV and attention throughput depends on targeting each architecture's dedicated matrix instructions and warp/wave scheduling idioms rather than relying solely on generic scalar or vector FMA loops.

### Implementation Architecture
- **Capability-gated catalog selection.** Each target plugin declares hardware matrix capabilities in `src/flagmega/compiler/targets/<vendor>/`, and L3/L4 implementation selection matches IR ops against platform catalogs while rejecting incompatible recipes (for example, `without_untemplated_fp8_mma` in `compiler/core/codegen/triton/families/selection/loader.py` guards `fp8_mma` microkernels):
  - **NVIDIA:** `wmma` (`sm89`/`sm90`/`sm120`), Hopper `mma_v3` (`sm90`), `fp8_mma` (`sm89`/`sm90`/`sm120`), `fp4_mma` (`sm120`), and `warp_specialize`.
  - **AMD RDNA:** `wmma` (`gfx1100`/`gfx1151`/`gfx1201`), `fp8_mma` (`gfx1201`), and software wave-ID `warp_specialize`.
  - **Ascend / Iluvatar / Enflame:** Ascend C220 Cube/Vector via Triton; Iluvatar `warp_specialize` + BI-V150 SME GEMV; Enflame `gcu_gemm` + `warp_specialize` (kept distinct from NVIDIA `mma_v3`/WGMMA).
  - **Hexagon / CPU / SpacemiT:** Hexagon `hvx` + `hmx_fp16` + `hmx_u8i8`; AArch64 CPU `neon`/`dotprod` and SVE dot-product kernels; SpacemiT K3 `rvv` + `ime2` (`bf16_ime2` panels in `compiler/core/codegen/cpp/platforms/spacemit/k3/package.py`).

### Generalization & Limitations
- **Generalization:** Rated **Medium · Kernel / HAL** ([Features §4](../reference/features.md#4-execution-launch--hardware-acceleration)) — adding a new matrix engine requires declaring capability flags and contributing platform microkernels/catalog entries.
- **Limitations:** Tile shapes and K/N divisibility constraints are architecture-specific, so unaligned shapes fall back to lower-throughput portable kernels; `espressif-esp32p4` executes scalar C++ (or optional `xesppie`) with no matrix ISA.

---

<a id="l2-prefetch"></a>
## 7. L2 Weight Prefetch

### Background & Motivation
Decode GEMV is memory-bandwidth bound, and short latency-bound epilogues (norms, collectives, activations) leave memory channels underutilized. Issuing non-blocking software prefetches overlaps upcoming weight-slab fetches with ongoing compute or idle HBM windows without altering numerical semantics.

### Implementation Architecture
- **NVIDIA PTX prefetch.** `compiler/core/codegen/triton/entrypoints/platforms/nvidia/launch_helpers.py.jinja` (`prefetch_helpers`) expands any render call carrying `prefetch_weights` into a `<symbol>__prefetch` helper that issues predicated `prefetch.global.L2` PTX instructions at 128-byte cache-line offsets.
- **AMD RDNA4 (`gfx1201`) scalar prefetch.** `compiler/core/codegen/triton/layout/platforms/amd/prefetch.py` (`add_next_invocation_qkv_prefetch`) inserts prefetch events in two regimes: (1) after the final GEMV of a reused decode layer function, reading the next invocation's `CALL_RECORD` displacement from `OFFSET_TABLE` to prefetch the upcoming QKV weight slab (capped at `MAX_PREFETCH_BYTES = 128 KiB`), and (2) lookahead prefetching for split-K GEMV tiles up to `MAX_TILE_PREFETCH_DISTANCE = 4`. `compiler/core/codegen/triton/entrypoints/platforms/amd/scalar_parameters.py.jinja` lowers each 4 KiB chunk (`PREFETCH_CHUNK_BYTES = 4096`) to `s_prefetch_data $1, 0x0, null, 31` (32 × 128 B). AMD C++ packages also invoke `_prefetch_weights` in `compiler/core/codegen/cpp/platforms/amd/package.py`.

### Generalization & Limitations
- **Generalization:** Rated **Medium · Kernel / HAL** ([Features §4](../reference/features.md#4-execution-launch--hardware-acceleration)) — adding another vendor requires one small instruction partial under `platforms/<vendor>/` plus schedule hooks.
- **Limitations:** Prefetch distances and byte budgets are statically planned at compile time (focused on QKV and split-K weight slabs) with no runtime cache-miss feedback; Ascend, Iluvatar, Enflame, SpacemiT, and Espressif currently omit generic prefetch events.

---

<a id="operator-profiling"></a>
## 8. Device-Side Operator Profiling & Typed Graph Trace

### Background & Motivation
Optimization loops require ground-truth per-operator device timings and step-level timelines, even on hosts where CUPTI is unavailable or restricted (`CUPTI_ERROR_INVALID_DEVICE`). FlagMega provides both compile-time device-timer instrumentation and zero-privilege event-based graph tracing.

### Implementation Architecture
- **Option gating.** `compiler/core/codegen/backend_options.py` enforces strict target/backend allowlists before codegen: `validate_triton_trace_option` admits `triton_trace` only on executable `nvidia-sm90` Triton builds, `validate_cpp_operator_profile_option` admits `cpp_operator_profile` only on executable `nvidia-sm120` C++ builds, and `validate_cpp_max_registers` applies to executable NVIDIA C++ targets (`sm89`/`sm90`/`sm120`).
- **C++ operator profile & Triton trace.** `compiler/core/codegen/cpp/operator_profile.py` and `runtime/profiling/operator_profile.py` (`ProfileSession`, `loaded_identity`) enforce schema `flagmega.cpp-operator-profile/v2` (`flagmega_launch_profile/v1`), allocating a `[events, ctas, 4]` `uint64` device trace buffer timed via device global timers and validating artifact SHA-256 identity. `compiler/core/codegen/triton/backend.py` and `runtime/profiling/diagnostic_resources.py` validate `triton_trace` configs against `abi/diagnostics/trace_schema.py`, query per-target diagnostic resource specs via `DeviceHal.diagnostic_resource_target_spec`, and reserve private trace workspace (`DeviceHal.minimum_workspace_bytes`).
- **Typed graph trace.** `runtime/profiling/graph_trace.py` (`GraphTrace`, `GRAPH_TRACE_SCHEMA = "flagmega.graph-trace/v1"`, `graph-trace.json`) temporarily wraps `PreparedKernel.launch`, `CppProgramLibrary`, and `_CppPackageLibrary` during one traced step, bracketing each launch with an injected device event clock (e.g., `TorchEventClock`, which delegates event clock labels and resolution probing to `DeviceHal.event_clock_source` / `event_clock_resolution_ns`) so `runtime/profiling/` stays device-agnostic and testable on CPU hosts without CUPTI.

### Generalization & Limitations
- **Generalization:** Rated **Good · Config / Params** ([Features §4](../reference/features.md#4-execution-launch--hardware-acceleration)) — the trace schemas and `GraphTrace` recorder are portable, with target rollout governed by `backend_options.py`.
- **Limitations:** `triton_trace` and `cpp_operator_profile` are currently allowlisted only to `nvidia-sm90` Triton and `nvidia-sm120` C++ respectively (Hexagon uses a separate `FLAGMEGA_HEXAGON_KERNEL_PROFILE=1` toggle); enabling `cpp_operator_profile` disables C++ graph capture and adds device-timer overhead.

---

<a id="embedded-packaging"></a>
## 9. Embedded / Bare-Metal Executable Packaging

### Background & Motivation
Edge RISC-V SoCs and NOMMU microcontrollers cannot host a Python/PyTorch/Triton runtime. FlagMega's C++ backend projects lowered buffer plans and runtime bindings directly into self-contained native executables and shared libraries tailored to each board's OS and loader ABI.

### Implementation Architecture
- **SpacemiT K3 (`compiler/core/codegen/cpp/platforms/spacemit/k3/`):**
  - `package.py` (`flagmega.spacemit-k3-runner/v2`) enforces a serial single-owner call graph (`grid == (1, 1, 1)`, no `cooperative_grid`, no partitioned `programs`, local single pool allocations), supports `native_runtime_dimensions`, and maps quantized/BF16 panels (`q4_panel_v2`, `q8_panel_v2`, `bf16_ime2`, etc.) into `ftt::kernels::strided`.
  - `build.py` compiles `libflagmega_generated.so` (`-DFTT_ARCH_SPACEMIT_K3 -DFTT_SPACEMIT_IME2 -DFTT_SPACEMIT_SPERT -lspert -ldl`, `-march=rv64gcv_...`) and a standalone C++ runner (`runner.c`, `-l:libjson-c.so.5`) either natively on `riscv64` or over SSH via `FLAGMEGA_K3_BUILD_HOST`, verifying RISC-V ELF64 headers (`is_riscv_elf`).
- **Espressif ESP32-P4 (`compiler/core/codegen/cpp/platforms/espressif/esp32p4/`):**
  - `package.py` (`artifact_runner.bflt`) requires a flat single-hart call graph (`grid == (1, 1, 1)`, no `distributed_entry` or `device_functions`), independent fixed FP32 external bindings, and a single contiguous allocation per `rdata`/`workspace` pool.
  - `build.py` cross-compiles C++20 kernels with `riscv32-esp-elf-g++` (`ESP32P4_CXX`, selectable `ESP32P4_ISA` from `rv32imac_zicsr_zifencei`, `rv32imafc_zicsr_zifencei`, or `+_xesppie`) and links `runner.c` using `riscv32-buildroot-linux-uclibc-gcc` (`ESP32P4_CC`) with `-Wl,-elf2flt=-r -Wl,-elf2flt=-s65536`, checking the `bFLT` magic header and SHA-256 `rdata` integrity.

### Generalization & Limitations
- **Generalization:** Rated **Low · Hardware-Bound** ([Features §2](../reference/features.md#2-codegen-backends--packaging)) — each embedded platform binds to its own loader ABI, linker flags, and C runner.
- **Limitations:** No shared bare-metal ELF/static-C deployment ABI exists across MCUs; ESP32-P4 supports only fixed static FP32 external shapes without multi-bucket or dynamic dimensions; building K3 binaries off-board requires an accessible `riscv64` SSH build host (`FLAGMEGA_K3_BUILD_HOST`).
