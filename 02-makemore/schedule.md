# 02 · Makemore 课程进度与教学大纲

- **先修要求**：已完成 `01-micrograd`，理解标量计算图与反向传播直觉。
- **课程目标**：掌握 Tensor 运算、Next-Token Prediction、NLL / 交叉熵、数据集划分、初始化与激活诊断、BatchNorm、手写 Tensor 反向传播以及层级上下文建模，顺利衔接 `03-transformer`。
- **统一节奏**：每讲遵循 **阅读讲义（`slides.html` / `slides.md`）→ 运行完整实验脚本 → 通过全部 pytest 校验 → 在 `notes.md` 记录结果与分析**。

## 7 讲课程表

| 讲次 | 主题 | 讲义 | 核心内容与验收标准 | 状态 / 完成日期 |
|---|---|---|---|---|
| Lecture 01 | [01 · Bigram](01-bigram/README.md) | [slides.md](01-bigram/slides.md) · [slides.html](01-bigram/slides.html) | 词表与边界 token、计数 Bigram、神经 Bigram、NLL 与采样 | 待做 / — |
| Lecture 02 | [02 · Context MLP](02-mlp/README.md) | [slides.md](02-mlp/slides.md) · [slides.html](02-mlp/slides.html) | 按词划分 train/dev/test、字符 Embedding、固定上下文 MLP 与训练评估 | 待做 / — |
| Lecture 03 | [03 · 训练诊断](03-diagnostics/README.md) | [slides.md](03-diagnostics/slides.md) · [slides.html](03-diagnostics/slides.html) | 初始 logits 尺度、Kaiming 初始化、tanh 饱和率、梯度与更新比率 | 待做 / — |
| Lecture 04 | [04 · BatchNorm](04-batchnorm/README.md) | [slides.md](04-batchnorm/slides.md) · [slides.html](04-batchnorm/slides.html) | BatchNorm 前向传播、可学习缩放偏移、train/eval 切换与 running stats | 待做 / — |
| Lecture 05 | [05 · Tensor Backprop](05-backprop/README.md) | [slides.md](05-backprop/slides.md) · [slides.html](05-backprop/slides.html) | 手写交叉熵、BatchNorm、线性层与 Embedding 反向传播，与 autograd 对齐 | 待做 / — |
| Lecture 06 | [06 · WaveNet](06-wavenet/README.md) | [slides.md](06-wavenet/slides.md) · [slides.html](06-wavenet/slides.html) | 分层两两合并（FlattenConsecutive）、扩展上下文感受野与模块化训练 | 待做 / — |
| Lecture 07 | [07 · 结课对比](07-capstone/README.md) | [slides.md](07-capstone/slides.md) · [slides.html](07-capstone/slides.html) | 同一数据划分下的多模型横向比较、参数效率分析与训练闭环复盘 | 待做 / — |

## 各讲命令速查

所有命令均从仓库根目录执行（沿用根目录 `pyproject.toml` 环境）。开始前先确认课程脚手架健康：

```bash
uv run pytest -q 02-makemore/check_scaffold.py
```

### Lecture 01 · 计数与神经 Bigram
- 讲义：[01-bigram/slides.md](01-bigram/slides.md) · [01-bigram/slides.html](01-bigram/slides.html)
- 运行实验：`uv run python 02-makemore/01-bigram/lab01_bigram.py`
- 校验测试：`uv run pytest -q 02-makemore/01-bigram/check_lab01_bigram.py`

### Lecture 02 · 固定上下文与 Character MLP
- 讲义：[02-mlp/slides.md](02-mlp/slides.md) · [02-mlp/slides.html](02-mlp/slides.html)
- 运行实验：`uv run python 02-makemore/02-mlp/lab02_mlp.py`
- 校验测试：`uv run pytest -q 02-makemore/02-mlp/check_lab02_mlp.py`

### Lecture 03 · 初始化与训练诊断
- 讲义：[03-diagnostics/slides.md](03-diagnostics/slides.md) · [03-diagnostics/slides.html](03-diagnostics/slides.html)
- 运行实验：`uv run python 02-makemore/03-diagnostics/lab03_diagnostics.py`
- 校验测试：`uv run pytest -q 02-makemore/03-diagnostics/check_lab03_diagnostics.py`

### Lecture 04 · BatchNorm 与 train/eval 状态
- 讲义：[04-batchnorm/slides.md](04-batchnorm/slides.md) · [04-batchnorm/slides.html](04-batchnorm/slides.html)
- 运行实验：`uv run python 02-makemore/04-batchnorm/lab04_batchnorm.py`
- 校验测试：`uv run pytest -q 02-makemore/04-batchnorm/check_lab04_batchnorm.py`

### Lecture 05 · 手写 Tensor 反向传播
- 讲义：[05-backprop/slides.md](05-backprop/slides.md) · [05-backprop/slides.html](05-backprop/slides.html)
- 运行实验：`uv run python 02-makemore/05-backprop/lab05_backprop.py`
- 校验测试：`uv run pytest -q 02-makemore/05-backprop/check_lab05_backprop.py`

### Lecture 06 · 分层上下文与 WaveNet
- 讲义：[06-wavenet/slides.md](06-wavenet/slides.md) · [06-wavenet/slides.html](06-wavenet/slides.html)
- 运行实验：`uv run python 02-makemore/06-wavenet/lab06_wavenet.py`
- 校验测试：`uv run pytest -q 02-makemore/06-wavenet/check_lab06_wavenet.py`

### Lecture 07 · 同口径模型比较与结课小结
- 讲义：[07-capstone/slides.md](07-capstone/slides.md) · [07-capstone/slides.html](07-capstone/slides.html)
- 运行实验：`uv run python 02-makemore/07-capstone/lab07_capstone.py`
- 校验测试：`uv run pytest -q 02-makemore/07-capstone/check_lab07_capstone.py`

## 结课标准

1. 全部 7 讲的 `check_lab0X_*.py` 与 `check_scaffold.py` 均通过。
2. 能够清晰解释每层张量 shape、交叉熵（NLL）含义、初始化与 tanh 饱和诊断、BatchNorm 的 train/eval 差异以及层级感受野的构造。
3. 在同一 word split 下完成 Bigram、MLP 与 WaveNet 的验证集 NLL 对比，并将结果与思考写入各讲 `notes.md`。

完成后进入下一课程：[03 · Transformer](../03-transformer/schedule.md)。
