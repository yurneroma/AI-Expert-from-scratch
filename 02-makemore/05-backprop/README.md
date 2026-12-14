# Lab 05 · 手写反向传播（Manual Backpropagation）

本课把 `Embedding -> Reshape -> Linear -> BatchNorm -> Tanh -> Linear -> CrossEntropy` 的前向计算图拆开到基础张量操作，完全不调用 `loss.backward()` 或 `autograd.grad`，纯手工反向推导出所有中间张量和 7 个可训练参数的梯度，并在 `float64` 下与 PyTorch Autograd 对齐到 `~1e-16` 精度。

## 配套材料

- **课程讲义**：[slides.md](slides.md)（15 页，含计算图全景、黄金形状法则、BatchNorm 双分支汇聚图与数值示例）
- **完整可运行代码**：[lab05_backprop.py](lab05_backprop.py)（含 5 个 `【重点环节】` 详细注释与一键精度对照 Demo）
- **自动测试**：[check_lab05_backprop.py](check_lab05_backprop.py)

## 快速运行

运行手写梯度 vs PyTorch Autograd 精度对照表：

```bash
uv run python 02-makemore/05-backprop/lab05_backprop.py
```

运行全部单元测试：

```bash
uv run pytest -q 02-makemore/05-backprop/check_lab05_backprop.py
```

## 核心知识点

1. **CrossEntropy + Softmax 合并求导**：`dlogits = (probs - one_hot) / B`。
2. **黄金形状法则**：`dX` 永远与 `X` 同形，前向广播对应反向 `sum(..., keepdim=True)`。
3. **BatchNorm 双分支汇聚**：`bndiff` 与 `hprebn` 各自沿两条路径影响 loss，反向梯度必须相加。
4. **Embedding 重复索引累加**：用 `dC.index_add_` 累加梯度，避免覆盖赋值丢梯度。
5. **`float64` 精度验证**：使用双精度将手写梯度与 Autograd 对齐至机器精度（`~1e-16`）。
