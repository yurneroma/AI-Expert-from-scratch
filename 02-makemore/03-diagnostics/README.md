# Lab 03 - 初始化与训练诊断

## 课程目标

不再只盯着 Loss 曲线盲猜，而是用数值体检工具直接观察神经网络内部的 **初始 logits、tanh 激活分布与饱和率、逐层梯度标准差、参数更新/数据比率（update-to-data ratio）**，理解 Kaiming 初始化为何有效。

## 学习材料

- 课程讲义：[slides.md](slides.md)
- 完整可运行代码：[lab03_diagnostics.py](lab03_diagnostics.py)
- 自动测试套件：[check_lab03_diagnostics.py](check_lab03_diagnostics.py)

## 一键运行

```bash
# 1. 运行三组初始化（Naive vs Kaiming vs Tiny）对比演示，并生成激活分布图
uv run python 02-makemore/03-diagnostics/lab03_diagnostics.py

# 2. 运行全部单元测试
uv run pytest -q 02-makemore/03-diagnostics/check_lab03_diagnostics.py
```

运行演示后，会在 `02-makemore/03-diagnostics/artifacts/init_comparison.png` 生成三种初始化的 `tanh` 激活分布叠加直方图。

## 代码核心结构（`lab03_diagnostics.py`）

1. **【重点环节 1/6】`recommended_weight_std`**：按 `gain / sqrt(fan_in)` 计算 Kaiming 初始化标准差。
2. **【重点环节 2/6】`tensor_statistics`**：脱离计算图计算均值、总体标准差（`unbiased=False`）、极值与零占比。
3. **【重点环节 3/6】`tanh_saturation_fraction`**：统计 `|h| > 0.97` 的饱和神经元比例。
4. **【重点环节 4/6】`gradient_statistics`**：汇总逐层参数梯度统计，遇到 `grad is None` 立即报错。
5. **【重点环节 5/6】`update_to_data_ratio`**：计算 $\log_{10}(\text{std}(\text{lr}\cdot g) / (\text{std}(W)+\varepsilon))$，判断是否接近 `-3.0` 健康区。
6. **【重点环节 6/6】`save_distribution_plot`**：基于无头 `FigureCanvasAgg` 保存多组张量的叠加密度直方图。
