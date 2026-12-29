# 内存卸载、权重流式传输与推测解码

> English: [`08-memory-offloading-and-speculative.md`](08-memory-offloading-and-speculative.md)

**阅读目标与耗时。** 在 15 分钟内，你将理解 FlagMega 如何管理超出设备显存的权重——涵盖只读
`rdata` `mmap` 驻留、MoE 冷专家异步预取、设备侧专家缓存、宿主机托管查表、Hexagon 分块流式释放
以及当前空白的直接 SSD/NVMe 卸载——并掌握可配置采样、MTP、DFlash2 与事务式校验如何加速解码。

**前置条件。** 请先阅读[ABI、自验证 v2 Artifact 与运行时隔离](04-abi-artifacts-and-runtime.zh-CN.md)以及
[特性与后端支持矩阵](../reference/features.zh-CN.md)。

```mermaid
flowchart LR
  subgraph Compiler["编译期卸载规划（模型无关）"]
    C0["导入期纯语义 IR（nn.moe_route + nn.grouped_matmul）"] --> C1["plan_offload Pass（--offload / --weight-budget-mib）"]
    C1 --> C2["TieredWeightBank + mem.bank_resolve / bank_stage_async / bank_wait"]
    C2 --> C3["统一 nn.grouped_matmul（BankSliceView 间接寻址）"]
  end
  subgraph HAL["正交 HostHal x DeviceHal 抽象"]
    H1["HostHal（OS 侧：mmap / madvise / mlock / pread / io_uring）"]
    H2["DeviceHal（设备侧：pin_host / stream / event / 异步 DMA / 可选 VMM）"]
  end
  subgraph Mem["内存卸载与权重流式传输"]
    M1["只读 rdata mmap 驻留"] --> M2["宿主机托管查表"]
    M1 --> M3["MoE 冷专家异步卸载与 LRU 缓存"]
    M1 --> M4["Hexagon 分块 rdata 与 FastRPC"]
    M5["直接 SSD/NVMe 异步卸载（未来层）"] -.-> M3
  end
  C3 --> M3
  H1 --> M1
  H1 --> M2
  H2 --> M3
  subgraph Spec["采样与推测解码"]
    S1["可配置采样（设备侧贪婪 / 宿主机 Top-k/p）"]
    S2["MTP 推测循环（1 <= k <= 5）"] --> S4["事务式校验与回滚"]
    S3["DFlash2 草稿器（SM120 高速路径）"] --> S4
  end
```

---

## 第一部分 · 内存卸载与权重流式传输

<a id="hal-host-device-split"></a>
### 0. 正交的 `HostHal` × `DeviceHal` 内存与搬运抽象

**背景与动机。** 权重卸载同时跨越两条正交轴：**宿主机 OS 轴**（Linux / Windows / macOS 的
虚拟内存映射、页缓存提示与块存储 IO）和**加速器驱动轴**（DMA 拷贝流、锁页主机页表注册与
可选虚拟显存 VMM）。若在 `runtime/memory/` 中直接混写 `libc.so.6` 与 `libcuda.so.1` 调用，
既会导致 `OS × Vendor` 组合膨胀，也会让非 NVIDIA 后端无法复用卸载调度器。

**实现架构。**
- **宿主机轴 — `HostHal`**（`src/flagmega/runtime/hal/host/base.py`、`linux.py`）：
  - 统一封装与加速卡无关的 OS 内存/文件原语：`map_readonly`、`unmap`、`advise_memory`
    （`WILLNEED`、`RANDOM`、`DONTNEED`、`HUGEPAGE`、`COLLAPSE`、`POPULATE_READ`）、
    `lock_pages`（`mlock`）、`advise_file`（`posix_fadvise`）、`pread` 及匿名大页分配。
  - 同 OS 下的全部加速器后端（NVIDIA、AMD、Ascend、Iluvatar、Enflame、Hexagon、CPU、
    SpacemiT）零改动共享同一份 `HostHal`。
- **设备轴 — `DeviceHal`**（`src/flagmega/runtime/hal/base.py`、
  `src/flagmega/runtime/hal/<vendor>/`）：
  - 统一封装加速器专有的搬运与驻留原语，按能力分层、可选降级：
    - **统一内存声明：** `is_unified_memory`（CPU / SpacemiT / UMA 目标为 `True`，
      主机锁页与 H2D DMA 自动退化为零拷贝 no-op）。
    - **异步搬运与同步（卸载必需，每后端约 30 行）：** `supports_async_offload`、
      `create_stream`、`create_event`、`record_event`、`wait_event`、`synchronize`、
      `mem_info`、`memcpy_h2d_async`、`memcpy_d2h_async`、`memcpy_d2d_async`。
    - **DMA 锁页主机内存（卸载必需，每后端约 20 行）：** `alloc_pinned`、`free_pinned`、
      `register_host`、`unregister_host`、`host_device_pointer`（硬件不支持 UVA 零拷贝时
      返回 `None`，上层自动走显式 staging 拷贝）。注意 OS 的 `HostHal.lock_pages`（防换出
      到 swap）与 `DeviceHal.register_host`（写入加速卡 IOMMU/DMA 页表）职责严格分离。
    - **弹性 VMM（可选）：** `supports_vmm`、`vmm_granularity`、`vmm_reserve_va`、
      `vmm_create_physical`、`vmm_map`、`vmm_unmap`、`vmm_set_access`、
      `vmm_release_physical`、`vmm_free_va`。不支持 VMM 的后端返回 `False` 自动跳过尾部借用。
- **架构 Lint 守护：** 规则 `arch/no-direct-driver-in-memory` 禁止 `src/flagmega/runtime/memory/**`
  直接 `ctypes.CDLL("libcuda...")` 或 `ctypes.CDLL("libc...")`，强制 OS 系统调用收口到
  `runtime/hal/host/`、厂商驱动调用收口到 `runtime/hal/<vendor>/`。

<a id="mmap-residency"></a>
### 1. 只读 `rdata` 零拷贝 `mmap` 驻留

**背景与动机。** 打包后的只读权重镜像（`rdata`）体积可达数十 GiB；加载时拷入私有堆会倍增
多进程 RSS 并拖慢启动。只读 `mmap` 可让多个推理进程直接共享 OS 页缓存中的热页。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/memory/readonly/residency.py`（`_map_readonly_rdata`、
  `_rdata_memory_actions`、`_apply_rdata_memory_policy`、`_copy_rdata_to_anonymous_huge_pages`、
  `_stream_readonly_image`），全部 OS `mmap`/`madvise`/`mlock`/`posix_fadvise` 调用委托给
  `HostHal`。
- **默认零拷贝路径：** 通过 `HostHal` 只读映射已校验 `rdata` 并以 `torch.frombuffer`
  暴露视图，写入会直接触发页故障以保护不可变权重。
- **按张量驻留策略：** 通过 `FLAGMEGA_RDATA_WILLNEED_TENSORS`、`FLAGMEGA_RDATA_MLOCK_TENSORS`、
  `FLAGMEGA_RDATA_THP_TENSORS`、`FLAGMEGA_RDATA_EXCLUDE_TENSORS` 或全镜像
  `FLAGMEGA_RDATA_ANON_THP=1` 调用 `HostHal` 的 `advise_memory`、`lock_pages` 或页对齐匿名
  大页重映射，拷贝后恢复只读并调用 `advise_file(DONTNEED)` 释放文件页缓存；ROCm 经
  `_stream_readonly_image` 通过 `DeviceHal` 锁页缓冲分块上卡。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中评为
**高 · 零适配**。覆盖所有共享 `HostHal` 的后端；镜像严格只读（不可原地重排），冷盘缺页仍会在
OS 缺页中断路径同步阻塞。

<a id="moe-cold-expert-offload"></a>
### 2. MoE 冷专家宿主机卸载与 Pinned Bank 异步预取

**背景与动机。** 稀疏 MoE 权重常超出单卡显存，而每步仅激活少量专家。将热专家常驻显存、冷专家
留在锁页主存中异步搬运，可在显存受限的 GPU 上运行超大 MoE 模型。

**实现架构。**
- **编译期模型无关 IR 设计：**
  - **导入期纯语义 IR：** 各模型导入器只产出标准的 `nn.moe_route` →
    `nn.grouped_matmul(x, W[E, N, K], expert_ids)` → `nn.moe_combine`，不含任何卸载特判或
    厂商专属 Op。
  - **编译选项驱动（`CompileOptions`）：** `--offload {none,auto,host}`、
    `--weight-budget-mib <MiB>`、`--expert-profile <path>`、`--dynamic-expert-slots <N>`。
  - **通用 `plan_offload` Pass（位于 `plan-layout` 阶段）：** 比较模型总权重字节数与单卡
    有效显存预算。预算充足时为空操作；超限时自动识别按第 0 维稀疏索引的 `[E, ...]` 专家权重，
    将其迁入格式无关的 `TieredWeightBank`（`src/flagmega/ir/bufferization/memory_pool.py`，
    通过 `BlockFormatTrait` 推导 NVFP4 / Q4_0 / Q6_K / FP8 / BF16 等任意格式的对齐槽布局），
    并在图中显式插入三个硬件/格式无关的 IR 原语（`src/flagmega/ir/ops/mem/`）：
    1. `mem.bank_resolve(bank_ref, ids, layer_id)` —— 查 `<layer, expert>` 常驻/缓存表得到
       命中槽地址（可选带 `effect("read_write", "bank_cache")` 更新设备侧 CLOCK 缓存）并生成
       冷搬运计划 `miss_plan`。
    2. `mem.bank_stage_async(bank_ref, miss_plan, stage_buf)` —— 发起异步主存（或未来 NVMe）
       搬运到 `stage_buf` 并返回异步完成令牌，将异步窗口显式暴露给调度器，使 `shared_expert`
       或常驻专家计算与 H2D 搬运自动重叠。
    3. `mem.bank_wait(token, resident_addrs, stage_buf)` —— 同步等待搬运完成并输出
       `BankSliceView`，直接喂给**保持不变的** `nn.grouped_matmul` 计算 Op。
  - **多 Bucket 与单阶段 Kernel 选择统一：** `small_t`（CUDA Graph）bucket 中
    `mem.bank_stage_async` 下沉为无宿主机同步的设备零拷贝 / mapped-ring 路径；`prefill`
    （动态 Eager）bucket 中下沉为 `DeviceHal` 异步拷贝流批量搬运与跨层预取。`nn.grouped_matmul`
    通过统一的 `families/ + <arch>.toml` 单阶段规则选择支持间接槽位寻址的 kernel variant。
- **运行时编排（基于 `DeviceHal`）：**
  - **核心模块：** `src/flagmega/runtime/offload/stager.py`（`ColdExpertPrefillStager`）、
    `src/flagmega/runtime/offload/plan.py`、`lookahead.py` 与
    `admission.py`，全部异步拷贝/流/事件/锁页均通过 `DeviceHal` 调用。
  - **多 Bank 异步重叠：** 优先分配 4 组 bank × `MAX_STAGE_SLOTS=32` 设备暂存槽，显存紧张时
    回落至 2 组 bank × `STAGE_SLOTS=8`；在 `copy_stream` 上发起 `DeviceHal.memcpy_h2d_async`，
    借助 `cold_copied`/`cold_consumed` 事件与计算流上的常驻 MMA 并行重叠。
  - **双模式预取与准入：** 稀疏模式逐层快照冷路由、支持跨层预拷贝（`COPY_AHEAD_MIN_TOKENS=256`、
    `COPY_AHEAD_EXPERTS=16`），并在 `active_tokens < PREFILL_ADMIT_MAX_TOKENS`（512，每层最多
    `MAX_SPARSE_ADMIT_PER_LAYER=24`）时将热专家 D2D 晋升；达到 `LOOKAHEAD_TOKEN_THRESHOLD=8192`
    时 `begin_prefill` 切入稠密前瞻，第 0 层前一次回读驻留表后跨层无同步预取。

**泛化性与限制。** IR/规划/运行时编排为**较高 · 仅少量参数/声明**（任意后端在 `DeviceHal` 实现
`supports_async_offload` 与锁页内存即可复用整套 `plan_offload`、`mem.bank_*` 与
`ColdExpertPrefillStager`）；峰值间接槽位 `grouped_matmul` 微内核为**中 · 需微内核或 HAL 适配**。
未命中仍受 PCIe H2D 带宽与锁页主存制约；C++ / FTT 后端暂未接入专家库执行。

<a id="expert-lru-cache"></a>
### 3. 设备侧专家 LRU 缓存

**背景与动机。** 静态热/冷专家划分在话题切换时命中率骤降。在常驻显存区维护设备侧缓存，可随
路由局部性动态置换专家而不引入逐 token 宿主机同步。

**实现架构。**
- **核心模块：** `src/flagmega/contracts/expert_cache.py`（`MAX_SLOTS=256`、`REFERENCE_WORDS=4`、
  `SLOT_COUNT`、`FIRST_SLOT`、`HAND`、`HITS`、`MISSES`、`COPY_MASK`、`REFERENCES`、
  `CACHE_HEADER=11`）与 `src/flagmega/runtime/offload/expert_cache.py`（`cache_tables`、
  `cold_slot_sources`、`TailBorrowController`）。
- **偏移表后缀与 CLOCK：** `cache_tables` 在 `<layer, expert>` 偏移表后追加 `resident_address`
  与每层二次机会 CLOCK（近似 LRU）元数据，并在通过 `DeviceHal.alloc_pinned` 分配的锁页主存中
  建立动态核心槽影子副本以防淘汰丢数；在 IR 上由带 `effect("read_write", "bank_cache")` 的
  `mem.bank_resolve` 显式建模。
- **尾部显存借用（可选 `DeviceHal.supports_vmm`）：** `TailBorrowController` 将尾部常驻槽临时借给
  prefill 临时区或弹性 VMM KV 页（`borrow_kv_pages`、`return_kv_page`），借出时置冷偏移，归还时
  通过 `DeviceHal` 异步拷贝恢复权重并修复 CLOCK 不变量（`_restore_clock_slots`）；在
  `DeviceHal.supports_vmm == False` 的后端自动安全跳过。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#5-内存管理offloading-与权重流式传输)中评为
**中 · 需微内核或 HAL 适配**。受编译期 `MAX_SLOTS=256` 硬上限约束；对应目标与量化格式需提供
CLOCK 更新与间接槽位微内核，尚无多卡缓存协同。

<a id="host-staged-tables"></a>
### 4. 宿主机托管查表（Host-Staged Lookup Tables）

**背景与动机。** 超大 Embedding、逐层嵌入（PLE）与 N-gram 哈希表占用数 GiB，但每步仅访问
极少数行。在宿主机按行查表解码后上传，可为计算权重与 KV Cache 腾出显存。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/host_staged/decode_entry.py`（`HostStagedDecodeEntry`）、
  `src/flagmega/runtime/memory/host_tables/`（`store.py`、`embeddings.py`、`pages.py`）、
  `src/flagmega/runtime/memory/host_tables/pages.py`（`HostTablePages`、
  `_HostRowFile`、`_populate_lookup_mapping`）与 `src/flagmega/runtime/memory/host_tables/{gguf_tables,gguf_decoding,ngram_hash}.py`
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
- **核心模块：** `src/flagmega/compiler/core/codegen/cpp/platforms/hexagon/chunks.py`（`chunks_of`、
  `chunk_table`、`TABLE_MAGIC`、`TABLE_SYMBOL="flagmega_rdata_chunk_table"`、
  `plan_finished_chunks`）、`chunk_projection.py`（`attach_hexagon_rdata_chunks`）与
  `src/flagmega/compiler/core/codegen/cpp/ftt/include/ftt/arch/hexagon/memory.h`。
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
- **当前状态：** **尚未实现。** `readonly/residency.py` 与 `host_tables/pages.py` 的磁盘读取完全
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
- **宿主机采样路径：** `src/flagmega/serving/core/sampling.py` 提供 `SamplingConfig(temperature,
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
- **核心模块：** `src/flagmega/serving/speculative/step.py`（`SpeculativeStep`、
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
- **编译器与 Artifact 主路径（模型/硬件无关）：**
  - **导入器：** `src/flagmega/compiler/models/dflash2/`（`DFlash2Config`、`DFlash2Importer`、
    `blocks.py`、`quantize.py`）将任意 `DFlash2DraftModel` checkpoint（BF16 或 group-32
    `q8_0` 量化）解析为两个标准 High-Level IR 模块（`commit` 与 `draft`），完全使用 FlagMega
    标准算子（`nn.rms_norm`、`math.matmul`、`nn.dynamic_conv`、`nn.rotary_embedding`、
    支持动态 `prefix_tokens` 的 `nn.scaled_dot_product_attention`、`math.silu`、`tensors.*`）。
  - **目标自适应微内核调度：** 在 `nvidia-sm120` 上由编译器调度器自动选择
    `dynamic_conv/sm120_fast`、`sdpa/sm120_flash`（小块前缀注意力）与
    `quantized_matmul/sm120_q8_mma`；在其余目标（`nvidia-sm90`、`amd-gfx1201` 等）上自动选择
    便携 Triton kernel（`dynamic_conv/portable`、`sdpa/portable`、`quantized_matmul/portable`）。
  - **Serving 与打包：** `src/flagmega/serving/speculative/`（`drafter_protocol.py`、`vocab_map.py`、
    `compiled_drafter.py`、`dflash2_speculative.py`）提供参数化 `VocabShortlist`、设备无关
    `candidate_selector_walk_torch` 与基于 `DeviceHal` 同步的 `CompiledDFlash2DrafterRuntime`；
    `src/flagmega/artifacts/speculative/dflash2.py` 支持为任意 Triton 目标打包 `commit/` + `draft/`
    编译产物。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#6-推测解码与采样)中评为
**较高 · 仅少量参数/声明**。DFlash2 全链路已完全纳入标准编译器与 artifact 体系，零模型与硬件
硬编码；当前仅支持 batch-one 推测会话。

<a id="transactional-verify"></a>
### 10. 事务式推测校验与状态回滚

**背景与动机。** 混合注意力 + GDN/卷积 + PLE 模型每步都会改写循环状态；若拒绝草稿时仅截断
KV `seq_lens`，循环与卷积状态将被破坏。

**实现架构。**
- **核心模块：** `src/flagmega/runtime/host_staged/verify_transaction.py`（`VerifyTransaction`）与
  `src/flagmega/runtime/host_staged/verify.py`（`HostStagedVerify`）。
- **多状态原子提交：** 为每个宽度复用地址稳定缓冲（`outputs`、`logits`、`packed_q8_staging`、
  `seeds`、`next_tokens_8`）、`taps_ready`/`committed` 事件与 `commit_stream`。`verify_into`
  写入逐行轨迹而不改写活跃指针；`commit_verify(n_keep, ...)` 在 `commit_stream` 上发射
  `verify_commit_fused_960cta`，原子推进 Paged KV、DSA 索引缓存、PLE 历史与 GDN 循环/卷积状态
  （支持可选 `lazy_gdn` 刷回）。`_require_committed` 阻止存在未提交前缀时继续推进。
- **图快速路径与回退：** `VerifyTransaction` 将事件、流、图捕获（`graph_cls`/`graph_ctx`）与
  图实例化（`instantiate_graph`）全部收敛到 `DeviceHal`。提供图捕获的后端（如 NVIDIA 经
  `cuda_async_submit().instantiate(graph)`，且未设 `FLAGMEGA_DISABLE_CUDA_GRAPH=1`）按流、
  模式与张量 `(data_ptr, shape, dtype, stride)` 守卫重放；其余后端自动回退到 eager `launch()`。

**泛化性与限制。** 在[特性矩阵](../reference/features.zh-CN.md#6-推测解码与采样)中评为
**较高 · 仅少量参数/声明**。事务提交契约、HAL 流/事件抽象与 eager 路径可跨后端复用（含
Hexagon shadow-state 校验），任何实现 `graph_cls`/`graph_ctx`/`instantiate_graph` 的
`DeviceHal` 均可自动启用图重放。

---

## 相关文档

- [特性与后端支持矩阵](../reference/features.zh-CN.md) —— 全后端支持评级与对应回归测试。
- [ABI、自验证 v2 Artifact 与运行时隔离](04-abi-artifacts-and-runtime.zh-CN.md) —— 执行包 ABI 与运行时生命周期。
- [Hexagon 部署指南](../guides/hexagon.zh-CN.md) —— 高通 DSP 上分块 `rdata` 与 FastRPC 集成说明。
