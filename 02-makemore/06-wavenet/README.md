# Lab 06 · WaveNet 层次化上下文模型（Hierarchical Context Model）

本课把扁平 MLP 改造成按二叉树逐层合并相邻字符的层次网络（`8 -> 4 -> 2 -> 1`），用参数共享与逐层扩大的感受野（Receptive Field）高效处理更长上下文，并复用了 Lab 04 支持 3D 输入的自定义 `BatchNorm1d`。

## 配套材料

- **课程讲义**：[slides.md](slides.md)（14 页，含二叉树感受野图解、`FlattenConsecutive` 张量手术、3D BatchNorm 与采样双陷阱）
- **完整可运行代码**：[lab06_wavenet.py](lab06_wavenet.py)（含 4 个 `【重点环节】` 详细注释、逐层 Shape 追踪与快速训练生成 Demo）
- **自动测试**：[check_lab06_wavenet.py](check_lab06_wavenet.py)

## 快速运行

运行逐层形状追踪、快速训练与名字生成 Demo：

```bash
uv run python 02-makemore/06-wavenet/lab06_wavenet.py
```

运行全部单元测试：

```bash
uv run pytest -q 02-makemore/06-wavenet/check_lab06_wavenet.py
```

## 核心知识点

1. **`FlattenConsecutive(g)`**：把 `(B, T, C)` 精确重排为 `(B, T // g, C * g)`，绝不丢弃批维度。
2. **`HierarchicalBlock`**：`FlattenConsecutive -> Linear(bias=False) -> BatchNorm1d -> Tanh`，在时间维上共享权重（等价于 1D 卷积）。
3. **`WaveNetNameModel`**：校验 `block_size == group_size ** L`，堆叠 `L` 层层次块，并用 `x.squeeze(1)`（绝不用 `x.squeeze()`）安全输出 `(B, vocab_size)`。
4. **`sample_wavenet`**：采样时临时切换 `eval()`、在 `torch.no_grad()` 下使用调用方的 `generator` 自回归生成，并通过 `try...finally` 恢复原始 `train/eval` 模式。
