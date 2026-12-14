# Lecture 02 · Context MLP 语言模型

复现 Bengio et al. (2003) 的神经概率语言模型核心结构：用固定长度上下文 `T` 预测下一个字符，并联合学习字符向量表 **Embedding `C`** 与两层 **MLP**。

```text
indices (B, T) -> C[X] (B, T, E) -> concat (B, T*E) -> Linear + tanh (B, H) -> Linear -> logits (B, V)
```

## 学习资料

- 课程讲义：[slides.md](slides.md)（14 页，面向零基础，含形状链、避坑指南与真实 NLL 对比）
- 可运行代码：[lab02_mlp.py](lab02_mlp.py)（完整实现，按 `【重点环节 1/6】` 至 `【重点环节 6/6】` 标注）
- 个人笔记：[notes.md](notes.md)

## 一键运行

```bash
# 运行教学演示（"ab" 形状追踪 + 真实 names.txt 训练 2000 步与采样）
uv run python 02-makemore/02-mlp/lab02_mlp.py

# 运行全部单元测试
uv run pytest -q 02-makemore/02-mlp/check_lab02_mlp.py
```

## 代码阅读路线（`lab02_mlp.py`）

1. **`【重点环节 1/6】`** `split_words`：按完整名字切分 `train / dev / test`，防止验证集数据泄漏。
2. **`【重点环节 2/6】`** `build_context_dataset`：用滑动窗口把每个名字展开为 `(N, T)` 与 `(N,)`。
3. **`【重点环节 3/6】`** `initialize_parameters`：初始化 `C, W1, b1, W2, b2`，先缩放再 `requires_grad_()` 保证叶子张量。
4. **`【重点环节 4/6】`** `mlp_logits` & `evaluate_mlp_loss`：完整前向传播（保留 `B=1` 维度）与无梯度 NLL 评估。
5. **`【重点环节 5/6】`** `train_mlp`：可复现的 mini-batch SGD 训练循环。
6. **`【重点环节 6/6】`** `sample_mlp`：从 `[., ..., .]` 出发的滑动窗口自回归采样。

## 推荐延伸实验

- **上下文长度对比**：固定其他参数，比较 `block_size = 1, 2, 3, 5` 的 `train / dev NLL`。
- **模型容量对比**：比较小模型 `(E=2, H=50)` 与大模型 `(E=10, H=200)`，观察欠拟合与过拟合趋势。
