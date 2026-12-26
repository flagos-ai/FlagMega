# 跑通第一个模型

> English: [`first-model.md`](first-model.md)

**完成本页后你将获得：** 一个针对真实 checkpoint 编译并验证通过的可执行 artifact，以及在
GPU 上完成一次 batch-one decode 的实跑结果（包括 logits 和 greedy 下一个 token）。
**预计耗时：** 20–40 分钟，主要耗时在首次编译。

本页以 NVIDIA H800 上的 Llama 3.2 1B Instruct BF16 为例。其余受支持模型家族只需换用对应
target 即可按相同路径运行；具体命令见[示例目录](https://github.com/flagos-ai/FlagMega/blob/main/examples/README.md)。

## 开始之前

- 已安装对应后端的 FlagTree 与 FlagMega —— 见[安装](installation.zh-CN.md)。
- 本地准备好 checkpoint。本页使用包含 `config.json` 与权重文件的 Llama 3.2 1B Instruct
  BF16 `safetensors` 目录，请按发布方许可自行获取。
- 一张空闲 GPU。请显式设置 `CUDA_VISIBLE_DEVICES`（AMD 平台设置 `HIP_VISIBLE_DEVICES`）。

CLI 默认使用 `--target nvidia-sm90`；在脚本中请每次都显式指定目标。

## 1. 导入与检查

导入整个解码器，而不仅仅是 layer 0：

```sh
export CUDA_VISIBLE_DEVICES=0
CHECKPOINT=/path/to/Llama-3.2-1B-Instruct
WORK_DIR="$(mktemp -d)"

flagmega import --model "$CHECKPOINT" --full-model \
    --output "$WORK_DIR/imported.py"

flagmega verify "$WORK_DIR/imported.py" --expect-stage imported
flagmega inspect "$WORK_DIR/imported.py" | head -40
```

导入器会生成一个有界动态解码器。在本教程中，后续通过 `--bucket decode` 编译其单 token
执行点。

`inspect` 会输出 stage、dialect、节点数、metadata、constant recipes 以及 selection points。
在 `imported` 边界尚未产生分布方案或 kernel 选择——这些内容会在流水线提出候选方案后出现。

## 2. 编译

可以用一条命令端到端完成导入与编译：

```sh
flagmega compile --model "$CHECKPOINT" --full-model --bucket decode \
    --target nvidia-sm90 --emit-executable --output "$WORK_DIR/artifact"
```

也可以直接编译刚才检查过的 IR checkpoint：

```sh
flagmega compile --input "$WORK_DIR/imported.py" --checkpoint "$CHECKPOINT" \
    --target nvidia-sm90 --emit-executable --output "$WORK_DIR/artifact"
```

当以编辑过的 `--input` IR 作为输入且其中包含只读权重缓冲区时，必须同时传入 `--checkpoint`：
编译器需要读取源权重来物化打包后的只读数据镜像。`--emit-executable` 表示生成可执行 kernel；
不加该参数时产出的是纯编译器 IR artifact。

首次编译会偏慢，因为 FlagTree 需要首次编译 kernel。重复构建时可通过
`--rdata-cache-dir "$WORK_DIR/cache"` 复用打包权重镜像。

### 编译过程做了什么

| 阶段组 | 执行内容 |
| --- | --- |
| Import | 根据 `config.json` 分派到 Llama 导入器，将模型转为带类型的 Python IR。 |
| Rewrite | 完成门控/注意力分解、归一化与统计融合、权重打包以及常量处理。 |
| Select | 面向 `nvidia-sm90` 提出并选定分布方案与 kernel 实现。 |
| Lower | 将选定方案后的计算图降为 TIR，进而生成缓冲区规划与调用调度。 |
| Emit | 写出生成 kernel、`ir/final.py`、manifest 以及打包后的只读权重。 |

完整的 stage 列表及其输入/输出状态见[阶段参考](../reference/stages.zh-CN.md)。

## 3. 验证 Artifact

```sh
flagmega artifact verify "$WORK_DIR/artifact"
```

验证过程会加载 manifest 与最终 IR，检查所有登记的 section 是否齐全且一致。在运行前务必执行
验证；跨机器拷贝 artifact 后也应重新验证。目录结构见[Artifact 格式](../reference/artifact-format.zh-CN.md)。

## 4. 运行一步 Decode

构造一个 `int32` 类型的单 token id 张量，然后运行该 artifact：

```sh
python - "$WORK_DIR/input.pt" <<'PY'
import sys
import torch

torch.save(torch.tensor([128000], dtype=torch.int32), sys.argv[1])
PY

flagmega artifact run "$WORK_DIR/artifact" --input "$WORK_DIR/input.pt" \
    --device cuda:0 --output "$WORK_DIR/output.pt"
```

对于有状态的 artifact，可用 `--steps` 连续执行多步。只给 1 份输入并设置 `--steps 3` 时，
每步会复用同一个张量；给 3 份输入时则每步消费一份。paged KV cache 状态会在各步之间自动传递。

## 5. 读取输出

```sh
python - "$WORK_DIR/output.pt" <<'PY'
import sys
import torch

output = torch.load(sys.argv[1], weights_only=True)
assert torch.isfinite(output["logits"]).all()
print("next token:", output["next_token"].item())
print("logits shape:", tuple(output["logits"].shape))
PY
```

保存的输出包含 logits、greedy 下一个 token，以及本步执行后的 paged KV cache。`next_token`
是主机端可直接读取的标量；保留 `logits` 则便于与参考实现做数值核对，而不必只看 token id。

## 常见报错

| 报错 | 常见原因 | 解决方法 |
| --- | --- | --- |
| `FlagMega has no full-model importer for architectures=…` | 模型家族不受支持，或 `config.json` 不在该目录 | 对照根目录 README 中的支持列表，并将 `--model` 指向包含 `config.json` 的目录。 |
| `Importer dispatch is ambiguous` | 两个导入器规格同时匹配该配置 | 请上报缺陷；注册表要求唯一匹配。 |
| `Executable artifacts with readonly-data buffers require a checkpoint` | 使用 `--emit-executable` 编译编辑后的 IR 但未提供 `--checkpoint` | 补充 `--checkpoint` 参数。 |
| `Unknown FlagMega target` | 拼写错误或当前构建未包含该 target | 执行 `python -m flagmega --help` 查看受支持的 target 列表。 |
| 打包阶段内存不足（OOM） | 源 checkpoint 与打包镜像同时占用超过可用内存 | 使用 `--rdata-cache-dir`、关闭其他任务，或先编译单层验证。 |
| 修改 codegen 后 `artifact verify` 失败 | 生成源码已过期 | 重新生成 artifact，不要手动编辑生成源码。 |

更多排查方法见[故障排查](../troubleshooting.zh-CN.md)。

## 下一步

- [编辑与恢复](../guides/edit-and-resume.zh-CN.md) —— 在决策前停下、修改方案并继续编译。
- [Artifact 使用指南](../guides/artifacts.zh-CN.md) —— 了解目录内部构成以及如何通过代码调用。
- [服务与对话](../guides/serving.zh-CN.md) —— 将 artifact 接入带指标统计的对话会话。
