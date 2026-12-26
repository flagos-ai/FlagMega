# 内存卸载、权重流式传输与推测解码

> English: [`08-memory-offloading-and-speculative.md`](08-memory-offloading-and-speculative.md)

**阅读目标与耗时。** 在 15 分钟内，你将理解 FlagMega 如何管理超出设备显存的权重——涵盖只读
`rdata` `mmap` 驻留、MoE 冷专家异步预取、设备侧专家缓存、宿主机托管查表、Hexagon 分块流式释放
以及当前空白的直接 SSD/NVMe 卸载——并掌握可配置采样、MTP、DFlash2 与事务式校验如何加速解码。

**前置条件。** 请先阅读[ABI、自验证 v2 Artifact 与运行时隔离](04-abi-artifacts-and-runtime.zh-CN.md)以及
[特性与后端支持矩阵](../reference/features.zh-CN.md)。

```mermaid
flowchart LR
  subgraph Mem["内存卸载与权重流式传输"]
    M1["只读 rdata mmap 驻留"] --> M2["宿主机托管查表"]
    M1 --> M3["MoE 冷专家异步卸载与 LRU 缓存"]
    M1 --> M4["Hexagon 分块 rdata 与 FastRPC"]
    M5["直接 SSD/NVMe 异步卸载（空白）"] -.-> M3
  end
  subgraph Spec["采样与推测解码"]
    S1["可配置采样（设备侧贪婪 / 宿主机 Top-k/p）"]
    S2["MTP 推测循环（1 <= k <= 5）"] --> S4["事务式校验与回滚"]
    S3["DFlash2 草稿器（SM120 高速路径）"] --> S4
  end
```

---

## 第一部分 · 内存卸载与权重流式传输

<a id="mmap-residency"></a>
### 1. 只读 `rdata` 零拷贝 `mmap` 驻留

**背景与动机。** 打包后的只读权重镜像（`rdata`）体积可达数十 GiB；加载时拷入私有堆会倍增
多进程 RSS 并拖慢启动。只读 `mmap` 可让多个推理进程直接共享 OS 页缓存中的热页。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/memory/readonly_residency.py`（`_map_readonly_rdata`、
  `_rdata_memory_actions`、`_apply_rdata_memory_policy`、`_copy_rdata_to_anonymous_huge_pages`、
  `_stream_readonly_image`）。
- **默认零拷贝路径：** 以 `mmap.ACCESS_READ` 映射已校验 `rdata` 并通过 `torch.frombuffer`
  暴露视图，写入会直接触发页故障以保护不可变权重。
- **按张量驻留策略：** 通过 `FLAGMEGA_RDATA_WILLNEED_TENSORS`、`FLAGMEGA_RDATA_MLOCK_TENSORS`、
  `FLAGMEGA_RDATA_THP_TENSORS`、`FLAGMEGA_RDATA_EXCLUDE_TENSORS` 或全镜像
  `FLAGMEGA_RDATA_ANON_THP=1` 调用 `libc.so.6` 的 `MADV_WILLNEED`（3）、`mlock` 或页对齐
  `MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED` + `MADV_HUGEPAGE`（14）重映射，拷贝后恢复
  `PROT_READ` 并以 `POSIX_FADV_DONTNEED` 释放文件页缓存；ROCm 经 `_stream_readonly_image`
  通过 256 MiB 锁页缓冲分块上卡，避免私有映射锁页膨胀。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中评为
**高 · 零适配**。覆盖所有 Linux 宿主机后端，但依赖 Linux `libc.so.6` `madvise` ABI、禁止原地
重排权重，且磁盘冷页缺失会在 OS 缺页路径同步阻塞。

<a id="moe-cold-expert-offload"></a>
### 2. MoE 冷专家宿主机卸载与 Pinned Bank 异步预取

**背景与动机。** 稀疏 MoE 权重常超出单卡显存，而每步仅激活少量专家。将热专家常驻显存、冷专家
留在锁页主存中异步搬运，可在显存受限的 GPU 上运行超大 MoE 模型。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/memory/host_offload.py`（`ColdExpertPrefillStager`）、
  `src/flagmega/runtime/memory/offload/host_offload_plan.py`、`host_offload_lookahead.py` 与
  `host_offload_admission.py`。
- **多 Bank 异步重叠：** 优先分配 4 组 bank × `MAX_STAGE_SLOTS=32` 设备暂存槽，显存紧张时
  回落至 2 组 bank × `STAGE_SLOTS=8`；在 `copy_stream` 上发起 `cuMemcpyHtoDAsync_v2`，借助
  `cold_copied`/`cold_consumed` 事件与计算流上的常驻 MMA 并行重叠。
- **双模式预取与准入：** 稀疏模式逐层快照冷路由、支持跨层预拷贝（`COPY_AHEAD_MIN_TOKENS=256`、
  `COPY_AHEAD_EXPERTS=16`），并在 `active_tokens < PREFILL_ADMIT_MAX_TOKENS`（512，每层最多
  `MAX_SPARSE_ADMIT_PER_LAYER=24`）时将热专家 D2D 晋升；达到 `LOOKAHEAD_TOKEN_THRESHOLD=8192`
  时 `begin_prefill` 切入稠密前瞻，第 0 层前一次回读驻留表后跨层无同步预取。后端由
  `supports_expert_bank(target)` 门控。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中评为
**中 · 需微内核或 HAL 适配**。当前仅 `TritonCodegenBackend.supports_expert_bank` 放行
`nvidia-sm120` NVFP4（`CppCodegenBackend` 返回 `False`）；未命中受 PCIe H2D 带宽与锁页主存制约。

<a id="expert-lru-cache"></a>
### 3. 设备侧专家 LRU 缓存

**背景与动机。** 静态热/冷专家划分在话题切换时命中率骤降。在常驻显存区维护设备侧缓存，可随
路由局部性动态置换专家而不引入逐 token 宿主机同步。

**实现架构。**
- **核心模块：** `src/flagmega/contracts/expert_cache.py`（`MAX_SLOTS=256`、`REFERENCE_WORDS=4`、
  `SLOT_COUNT`、`FIRST_SLOT`、`HAND`、`HITS`、`MISSES`、`COPY_MASK`、`REFERENCES`、
  `CACHE_HEADER=11`）与 `src/flagmega/runtime/memory/expert_cache.py`（`cache_tables`、
  `cold_slot_sources`、`TailBorrowController`）。
- **偏移表后缀与 CLOCK：** `cache_tables` 在 `<layer, expert>` 偏移表后追加 `resident_address`
  与每层二次机会 CLOCK（近似 LRU）元数据，并在锁页主存建立动态核心槽影子副本以防淘汰丢数。
- **尾部显存借用：** `TailBorrowController` 将尾部常驻槽临时借给 prefill 临时区或 2 MiB VMM
  KV 页（`borrow_kv_pages`、`return_kv_page`），借出时置冷偏移，归还时恢复权重并修复 CLOCK
  不变量（`_restore_clock_slots`）。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中评为
**中 · 需微内核或 HAL 适配**。受编译期 `MAX_SLOTS=256` 硬上限约束，仅限单卡 `nvidia-sm120`
Triton NVFP4，尚无多卡缓存协同或其他量化格式支持。

<a id="host-staged-tables"></a>
### 4. 宿主机托管查表（Host-Staged Lookup Tables）

**背景与动机。** 超大 Embedding、逐层嵌入（PLE）与 N-gram 哈希表占用数 GiB，但每步仅访问
极少数行。在宿主机按行查表解码后上传，可为计算权重与 KV Cache 腾出显存。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/memory/host_staging.py`（`HostStagedDecodeEntry`）、
  `src/flagmega/runtime/memory/host_tables/host_table_pages.py`（`HostTablePages`、
  `_HostRowFile`、`_populate_lookup_mapping`）与 `src/flagmega/runtime/ple_gguf.py`
  （`PleGgufHostTable`、`TokenEmbedGgufHostTable`、`ngram_rows`）。
- **页管理与解码流：** 校验 `manifest["host_staging"]` 并绑定 `ArtifactHostLookupTable` /
  `ArtifactHostTokenEmbedding` / `ExternalHostTokenEmbedding`；decode 离散查表设 `MADV_RANDOM`，
  批处理将行区间排序合并后批量 `MADV_WILLNEED` / `POSIX_FADV_WILLNEED`（支持 `mlock` /
  `MADV_POPULATE_READ` 锁页），在 CPU 解码 FP8/Q8_0/GGUF 行后经 `device_namespace` 上传。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中评为
**高 · 零适配**。通用于 GPU、CPU 与 Hexagon PLE 流水线，但面向 batch-one 有状态 decode（未接入
`ContinuousBatchEngine` 与 SpacemiT K3），行解码与 H2D 拷贝在宿主机 CPU 执行。

<a id="hexagon-chunked-rdata"></a>
### 5. 分块 `rdata` 流式释放与 FastRPC 卸载

**背景与动机。** Hexagon DSP 的 32 位 FastRPC 映射空间仅约 2.75 GB，无法装下完整模型分段；
按段同步映射/解除又会增加约 0.3 ms 延迟。

**实现架构。**
- **核心模块：** `src/flagmega/codegen/cpp/platforms/hexagon/chunks.py`（`chunks_of`、
  `chunk_table`、`TABLE_MAGIC`、`TABLE_SYMBOL="flagmega_rdata_chunk_table"`、
  `plan_finished_chunks`）、`chunk_projection.py`（`attach_hexagon_rdata_chunks`）与
  `src/flagmega/codegen/cpp/ftt/include/ftt/arch/hexagon/memory.h`。
- **分块表与投影：** `chunks_of` 在层边界（可按 `max_chunk_bytes` 合并）及独立权重（`token_embd`、
  `output_norm`）处切分 `rdata`，改写为附加参数 `ftt_rdata_chunk[k]`，并嵌入带校验和的
  `flagmega_rdata_chunk_table`（1–4096 块），由 `fmr_manifest_check_library` 与 manifest 核验。
- **最后读取者释放：** `plan_finished_chunks` 为每块最后一个消费者插入 `ftt_hexagon_chunk_done(base)`；
  DSP 侧 QuRT 后台线程 `ftt_window_worker` 将活跃映射控制在 `window_bytes_max = 2500 MiB` 内，
  及时解除已完成块并通过 `__wrap_HAP_mmap` 预映射下一段权重。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中评为
**低 · 强绑定硬件/格式**。强绑定 Hexagon FastRPC 模型，分块边界与释放点在编译期静态固定。

<a id="ssd-offloading"></a>
### 6. 直接 SSD / NVMe 异步卸载（当前空白与演进路线）

**背景与动机。** 当权重与超长上下文 KV Cache 同时超出显存与宿主机内存时，系统需要绕过 OS 页
故障停顿，实现直接异步 NVMe 权重流式加载与 SSD KV 分级溢出。

**实现架构（当前空白与演进路线）。**
- **当前状态：** **尚未实现。** `readonly_residency.py` 与 `host_table_pages.py` 的磁盘读取完全
  依赖 Linux `mmap` 页缓存及尽力而为的 `MADV_WILLNEED` / `POSIX_FADV_WILLNEED` 提示。
- **与显式异步 IO 的差异：** `mmap` 在冷块上同步缺页阻塞，模型超出主存时会引发双份缓冲与内核
  不可控换页抖动，缺少有界队列深度的异步完成调度与 NVMe-to-GPU DMA 直通，也无 KV SSD 溢出层。
- **所需抽象层：**（1）L0/L5 `O_DIRECT` + `io_uring`（可选 GPUDirect Storage）异步块 IO 引擎与
  对齐锁页环形缓冲；（2）带显式完成栅栏的权重预取器对接 `ColdExpertPrefillStager` 与
  `HostTablePages`；（3）在 `PagedKVBlockManager` 下扩展支持请求挂起/换入的 SSD KV 层。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中标为
**未实现**。在此之前，超出主存的模型有 `mmap` 抖动风险，KV Cache 亦仅限常驻显存。

---

## 第二部分 · 采样与推测解码

<a id="sampling"></a>
### 7. 可配置采样

**背景与动机。** 贪婪解码留在设备侧可省去全词表 logits 回传开销，在线服务则同时需要可复现的
temperature、top-k 与 top-p 采样。

**实现架构。**
- **设备侧贪婪路径：** `nn.greedy_sample` 经 `GreedySampleCandidateProvider` 降级为
  `distributed_argmax`（及 `sm120` `two_pass`）设备 kernel，仅回传单个 token ID。
- **宿主机采样路径：** `src/flagmega/serving/sampling.py` 提供 `SamplingConfig(temperature,
  top_k, top_p, seed)` 与 `sample_logits(logits, config, generator=...)`，`temperature == 0`
  走 `argmax`，否则执行温度缩放、top-k 截断、`top_p` 核采样掩码与独立随机种子 `torch.multinomial`，
  覆盖 `ContinuousBatchEngine`、`hexagon_backend` 与 `backend_requests`。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#6-推测解码与采样)中评为**高 · 零适配**。
非贪婪模式有 logits D2H 开销；尚无设备侧束搜索、语法约束或重复惩罚 kernel。

<a id="mtp-speculative"></a>
### 8. MTP 多 Token 预测推测解码

**背景与动机。** Batch-one 解码受访存带宽制约；单次前向并行校验 `k + 1` 行可将权重读取成本摊薄
到多个被接受的草稿 token。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/programs/speculative.py`（`SpeculativeStep`、
  `longest_greedy_prefix`、`speculative_step`）。
- **事务协议：** 严格校验 `1 <= k <= 5` 与 `target.supports_batched_prefix_commit`（拒绝
  decode-1 模拟）。每轮调用 `draft.propose(pending_token, k)` 与单次批量
  `target.verify_many((pending_token, *candidates))` 获取 `k + 1` 个贪婪输出，按
  `longest_greedy_prefix` 接受前缀加 1 个修正/奖励 token，并顺序提交：`proposal.prepare_commit`
  → `verification.commit_rows(accepted + 1)` → `proposal.commit()`，`finally` 中保证关闭。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#6-推测解码与采样)中评为
**较高 · 仅少量参数/声明**。只要编译出多 token verify bucket 即可跨后端复用，但限定 `1 <= k <= 5`、
仅支持贪婪前缀接受，且仅限 batch-one（未接入 `ContinuousBatchEngine`）。

<a id="dflash2-drafter"></a>
### 9. DFlash2 推测草稿器

**背景与动机。** 基于目标隐藏层抽头的轻量块草稿模型能在极低草稿延迟下获得远高于简单预测头的
多 token 接受率。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/programs/dflash2_drafter.py`（`DFlash2DrafterRuntime`）、
  `dflash2_speculative.py`（`DFlash2SpeculativeSession`）及
  `src/flagmega/runtime/programs/speculative_draft/`（`dflash2_context.py`、`dflash2_execution.py`、
  `dflash2_vocabulary.py`、`dflash2_weights.py`）。
- **模型与高速路径：** 消费 5 层目标抽头（`TAP_LAYERS=(19, 23, 27, 31, 35)`、`HIDDEN=2048`），
  维护 FP16 环形 KV（`CAPACITY=2112`）与 `DFlash2VocabMap`（`BASE_ROWS=24000` +
  `CONTEXT_ROWS=1024` FIFO 环、`HEAD_ROWS=25088` INT8 head），在 `CUDAGraph` 内串联动态 conv2、
  group-32 INT8 GEMM（`gemm_m8`、`gemm_bf16_m8`，可选 PDL）、`swa_gqa_attn_b8` 与
  `candidate_selector_walk` 产出 7 个草稿 token 及置信度。`DFlash2SpeculativeSession` 集成
  `DraftPolicy` 自适应窗口、异步宿主机 anchor 预载与延迟提交（`FLAGMEGA_DFLASH2_DEFER_COMMIT=1`）。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#6-推测解码与采样)中评为
**中 · 需微内核或 HAL 适配**。`DFlash2DrafterRuntime.load` 要求 CUDA `(12, 0)`（`nvidia-sm120`）、
SM120 JIT kernel、`CUDAGraph` 与配套 DFlash2 checkpoint，且仅支持 batch-one。

<a id="transactional-verify"></a>
### 10. 事务式推测校验与状态回滚

**背景与动机。** 混合注意力 + GDN/卷积 + PLE 模型每步都会改写循环状态；若拒绝草稿时仅截断
KV `seq_lens`，循环与卷积状态将被破坏。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/programs/verify_transaction.py`（`VerifyTransaction`）与
  `src/flagmega/runtime/programs/execution/host_bucket_verify.py`（`HostBucketVerify`）。
- **多状态原子提交：** 为每个宽度复用地址稳定缓冲（`outputs`、`logits`、`packed_q8_staging`、
  `seeds`、`next_tokens_8`）、`taps_ready`/`committed` 事件与 `commit_stream`。`verify_into`
  写入逐行轨迹而不改写活跃指针；`commit_verify(n_keep, ...)` 在 `commit_stream` 上发射
  `verify_commit_fused_960cta`，原子推进 Paged KV、DSA 索引缓存、PLE 历史与 GDN 循环/卷积状态
  （支持可选 `lazy_gdn` 刷回）。`_require_committed` 阻止存在未提交前缀时继续推进。
- **图快速路径与回退：** 在 CUDA（且未设 `FLAGMEGA_DISABLE_CUDA_GRAPH=1`）上，
  `VerifyTransaction.replay` 按流、模式与张量 `(data_ptr, shape, dtype, stride)` 守卫捕获
  `torch.cuda.CUDAGraph(keep_graph=True)` 并经 `cuda_async_submit().instantiate(graph)` 重放；
  非 CUDA 或禁图时直接退回 eager `launch()`。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#6-推测解码与采样)中评为
**较高 · 仅少量参数/声明**。事务提交契约与 eager 路径可跨后端复用（含 Hexagon shadow-state
校验），而 `CUDAGraph(keep_graph=True)` 高速路径限定 CUDA 且要求缓冲地址稳定。

---

## 相关文档

- [特性与后端支持矩阵](../reference/features.zh-CN.md) —— 全后端支持评级与对应回归测试。
- [ABI、自验证 v2 Artifact 与运行时隔离](04-abi-artifacts-and-runtime.zh-CN.md) —— 执行包 ABI 与运行时生命周期。
- [Hexagon 部署指南](../guides/hexagon.zh-CN.md) —— 高通 DSP 上分块 `rdata` 与 FastRPC 集成说明。
