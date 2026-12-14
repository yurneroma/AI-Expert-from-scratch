# Lab 04 - 从零实现 Batch Normalization

> 选修模块：帮助你深入理解深层网络稳定性与归一化原理，为后续学习 Transformer 中的 LayerNorm 打下直觉基础。

## 课程目标

从零实现同时支持 **2-D `(B, C)`** 和 **3-D `(B, T, C)`** 输入的 `BatchNorm1d`，并将其组装成深层 `BatchNormMLP`，彻底掌握：
- `nn.Parameter`（`gamma`/`beta`）与 `register_buffer`（`running_mean`/`running_var`）的区别；
- `train()` 与 `eval()` 双模式统计量切换，以及单样本（`B=1`）推理陷阱；
- 为何前置 `Linear` 需要设置 `bias=False`。

## 学习材料

- 课程讲义：[slides.md](slides.md)
- 完整可运行代码：[lab04_batchnorm.py](lab04_batchnorm.py)
- 自动测试套件：[check_lab04_batchnorm.py](check_lab04_batchnorm.py)

## 一键运行

```bash
# 1. 运行 4 层深 MLP「无 BN vs 有 BN」对比 + 单样本 train()/eval() 陷阱演示
uv run python 02-makemore/04-batchnorm/lab04_batchnorm.py

# 2. 运行全部单元测试
uv run pytest -q 02-makemore/04-batchnorm/check_lab04_batchnorm.py
```

## 代码核心结构（`lab04_batchnorm.py`）

1. **【重点环节 1/4】`BatchNorm1d.__init__`**：注册可学习参数 `gamma`/`beta` 与不接收梯度的缓冲区 `running_mean`/`running_var`。
2. **【重点环节 2/4】`BatchNorm1d.forward`**：校验输入维度（仅允许 2-D / 3-D），按 `dim=0` 或 `dim=(0, 1)` 计算总体方差，训练态在 `torch.no_grad()` 内 EMA 更新缓冲区，推理态只读缓冲区。
3. **【重点环节 3/4】`BatchNormMLP.__init__`**：以 `Linear(bias=False) -> BatchNorm1d -> Tanh` 堆叠多层隐藏块。
4. **【重点环节 4/4】`BatchNormMLP.forward`**：将词向量 `(B, T, E)` 展平为 `(B, T*E)` 并保留 batch 维，依次通过所有隐藏块与输出头。
