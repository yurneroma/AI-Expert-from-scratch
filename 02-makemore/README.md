# 02 · Makemore

一门从字符级 Bigram 出发、逐步构建现代神经语言模型训练闭环的 7 讲实践课程。课程完整覆盖概率建模、词嵌入与 MLP、训练诊断、BatchNorm、手写 Tensor 反向传播、层级感受野（WaveNet）以及同口径模型对比，为下一阶段进入 Transformer 打下扎实基础。

## 学习方式

每一讲都采用统一结构：**讲义（`slides.md` / `slides.html`）→ 一键运行完整实验（`lab0X_*.py`）→ 自动化校验（`check_lab0X_*.py`）→ 实验记录（`notes.md`）**。

- 在浏览器中直接打开各讲的 `slides.html`，支持 **幻灯片模式** 与 **讲义滚动模式** 一键切换，完全离线可用。
- 修改任意 `slides.md` 后，可重新渲染全部讲义：

```bash
uv run python 02-makemore/scripts/render_slides.py
```

- 检查课程目录、数据与运行环境：

```bash
uv run pytest -q 02-makemore/check_scaffold.py
```

## 7 讲课程大纲

| 讲次 | 主题 | 讲义 | 一键运行 Lab | Pytest 校验 |
|---|---|---|---|---|
| Lecture 01 | [计数与神经 Bigram](01-bigram/README.md) | [slides.md](01-bigram/slides.md) · [slides.html](01-bigram/slides.html) | `uv run python 02-makemore/01-bigram/lab01_bigram.py` | `uv run pytest -q 02-makemore/01-bigram/check_lab01_bigram.py` |
| Lecture 02 | [固定上下文与 Character MLP](02-mlp/README.md) | [slides.md](02-mlp/slides.md) · [slides.html](02-mlp/slides.html) | `uv run python 02-makemore/02-mlp/lab02_mlp.py` | `uv run pytest -q 02-makemore/02-mlp/check_lab02_mlp.py` |
| Lecture 03 | [初始化与训练诊断](03-diagnostics/README.md) | [slides.md](03-diagnostics/slides.md) · [slides.html](03-diagnostics/slides.html) | `uv run python 02-makemore/03-diagnostics/lab03_diagnostics.py` | `uv run pytest -q 02-makemore/03-diagnostics/check_lab03_diagnostics.py` |
| Lecture 04 | [BatchNorm 与 train/eval 状态](04-batchnorm/README.md) | [slides.md](04-batchnorm/slides.md) · [slides.html](04-batchnorm/slides.html) | `uv run python 02-makemore/04-batchnorm/lab04_batchnorm.py` | `uv run pytest -q 02-makemore/04-batchnorm/check_lab04_batchnorm.py` |
| Lecture 05 | [手写 Tensor 反向传播](05-backprop/README.md) | [slides.md](05-backprop/slides.md) · [slides.html](05-backprop/slides.html) | `uv run python 02-makemore/05-backprop/lab05_backprop.py` | `uv run pytest -q 02-makemore/05-backprop/check_lab05_backprop.py` |
| Lecture 06 | [分层上下文与 WaveNet](06-wavenet/README.md) | [slides.md](06-wavenet/slides.md) · [slides.html](06-wavenet/slides.html) | `uv run python 02-makemore/06-wavenet/lab06_wavenet.py` | `uv run pytest -q 02-makemore/06-wavenet/check_lab06_wavenet.py` |
| Lecture 07 | [同口径模型比较与结课小结](07-capstone/README.md) | [slides.md](07-capstone/slides.md) · [slides.html](07-capstone/slides.html) | `uv run python 02-makemore/07-capstone/lab07_capstone.py` | `uv run pytest -q 02-makemore/07-capstone/check_lab07_capstone.py` |

## 数据与记录

- 完整数据集位于 `02-makemore/data/names.txt`（缺失时可运行 `uv run python 02-makemore/scripts/download_names.py` 下载）。
- 仓库内置离线小数据集 `02-makemore/data/names_small.txt`，可用于快速冒烟测试。
- 详细学习节奏与验收标准见 [schedule.md](schedule.md)；每讲的实验指标与复盘结论记录在对应目录的 `notes.md`。
