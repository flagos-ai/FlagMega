# 快速开始：五分钟体验 IR

> English: [`quickstart.md`](quickstart.md)

**完成本页后你将获得：** 一个通过 Python 构建、验证并检查过的小型 IR checkpoint，以及两个
变体之间的完整 `diff` 示例。**无需 GPU、无需模型 checkpoint、无需权重。** **预计耗时：** 5 分钟。

前置条件：[安装](installation.zh-CN.md)。确保 Python 包可以正常导入；`verify` 和 `inspect`
本身不需要 GPU。

## 1. 构建一个模块

FlagMega 的 IR 就是普通的 Python 代码。`IRBuilder` 用于记录带类型的变量和算子调用，
`emit_module` 则写出可编辑的 checkpoint 文件。

```sh
python - <<'PY'
from flagmega import ir

builder = ir.IRBuilder(dialect="high_level", stage="imported")
tensor = ir.tensor_type("bfloat16", [1, 128])
x = builder.var("x", tensor, id="x")
y = builder.call("math.silu", [x], tensor, id="y")
builder.function("main", [x], [y])
ir.emit_module(builder.build(entry="main"), "silu.py")
PY
```

`silu.py` 不是 JSON dump，而是一个加载后就能重建整个模块的 Python 文件：顶部是类型定义，
随后是 builder 调用，最后是入口函数。用编辑器打开它，你会看到 `DIALECT`、`STAGE`、父语义
哈希以及普通的 Python 调用。

> 只加载你信任的 checkpoint。加载过程会执行文件中的 Python builder 代码。

## 2. 验证模块

```sh
flagmega verify silu.py
```

该命令会加载模块、检查其 schema 与 SSA 形式，并输出摘要：

```json
{
  "schema": "flagmega.cli/v1",
  "ok": true,
  "command": "verify",
  "input_semantic_hash": "…",
  "module": {
    "stage": "imported",
    "dialect": "high_level",
    "entry": "main",
    "nodes": 2,
    "functions": 1,
    "selections": 0
  }
}
```

使用 `verify --expect-stage imported --expect-dialect high_level` 可以断言模块确实处于你
预期的编译边界。这也是 agent 在恢复编译前防止“改错文件”的标准做法。

## 3. 检查模块

```sh
flagmega inspect silu.py
flagmega inspect silu.py --json
```

`inspect` 在摘要之外还会展示模块 metadata、constant recipes（常量配方）和 selection points
（选择点）。默认输出已经是格式化好的 JSON；加上 `--json` 则输出单行机器可解析格式。
selection points 表示后续可通过 `select` 命令覆盖的编译决策——在这个只有两个节点的模块中
数量为 0。

## 4. 对比两个变体

用 `math.sigmoid` 替换 `math.silu` 构建另一个同名结构的模块，再对两个 checkpoint 做 diff：

```sh
python - <<'PY'
from flagmega import ir

builder = ir.IRBuilder(dialect="high_level", stage="imported")
tensor = ir.tensor_type("bfloat16", [1, 128])
x = builder.var("x", tensor, id="x")
y = builder.call("math.sigmoid", [x], tensor, id="y")
builder.function("main", [x], [y])
ir.emit_module(builder.build(entry="main"), "sigmoid.py")
PY

flagmega diff silu.py sigmoid.py
```

`diff` 会报告发生变化的节点、各自的语义哈希，以及两个模块是否语义等价。它对比的是节点数据
和 constant recipes，而不是源文本排版，因此仅改格式不会被误报为语义变更。

## 字段含义

| 字段 | 含义 |
| --- | --- |
| `stage` | 模块当前所处的流水线边界。`imported` 是起点，`bufferized_tir` 是终点。 |
| `dialect` | IR 方言家族：计算图阶段为 `high_level`，张量 IR 为 `tir`，缓冲区分配后为 `bufferized_tir`。 |
| `semantic_hash` | 模块语义的内容哈希。恢复编译（resume）和溯源链都依赖它串联。 |
| `nodes` | 模块各函数中的操作节点总数。 |
| `selection_points` | 可被检查或覆盖的编译决策（如分布策略、kernel 实现）。 |
| `constant_recipes` | 描述常量/权重如何预处理的配方，无需实际加载权重。 |

## 5. 下一步

现在你已经掌握了编译器在各个阶段之间流转的基本工作单元。接下来可以尝试真实模型 checkpoint：

- [跑通第一个模型](first-model.zh-CN.md) —— 导入、编译、验证并运行真实模型。
- [IR 与方言](../design/01-ir-and-dialects.zh-CN.md) —— 深入了解完整模型：dialect、builder、文本转储与哈希。
- [编辑与恢复](../guides/edit-and-resume.zh-CN.md) —— 在任意编译边界停下、修改决策并继续。
