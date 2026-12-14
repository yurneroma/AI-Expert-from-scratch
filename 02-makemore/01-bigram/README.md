# Lecture 01 · Bigram 语言模型

从零实现两个“只看当前 1 个字符，预测下一个字符”的字符级语言模型：

1. **计数 Bigram**：统计 `(V, V)` 转移次数，加拉普拉斯平滑并按行归一化。
2. **单层神经 Bigram**：用 `(V, V)` 可学习权重 `W`、`F.cross_entropy` 与梯度下降，学出同一张条件概率表 `P(next_char | current_char)`。

## 学习资料

- 课程讲义：[slides.md](slides.md)（14 页，面向零基础，从 `"ab"` 手算走到真实 `names.txt`）
- 可运行代码：[lab01_bigram.py](lab01_bigram.py)（完整实现，按 `【重点环节 1/5】` 至 `【重点环节 5/5】` 标注）
- 个人笔记：[notes.md](notes.md)

## 一键运行

```bash
# 运行教学演示（迷你语料追踪 + 真实 names.txt 计数 vs 神经对比）
uv run python 02-makemore/01-bigram/lab01_bigram.py

# 运行完整对比实验并输出 artifacts/metrics.json
uv run python 02-makemore/01-bigram/run_lab01.py

# 运行全部单元测试
uv run pytest -q 02-makemore/01-bigram/check_lab01_bigram.py
```

## 代码阅读路线（`lab01_bigram.py`）

1. **`【重点环节 1/5】`** `build_vocab` & `build_bigram_counts`：固定 `.` 为 0 号边界符，统计 `(V, V)` 计数矩阵。
2. **`【重点环节 2/5】`** `counts_to_probabilities`：拉普拉斯平滑避免 `log(0) = -inf`，按行归一化。
3. **`【重点环节 3/5】`** `average_nll` & `sample_bigram`：用平均 NLL 对比均匀基线 `ln(27) ≈ 3.2958`，并用 `multinomial` 自回归生成名字。
4. **`【重点环节 4/5】`** `build_bigram_dataset` & `neural_bigram_loss`：把计数改写成 `(X, Y)` 监督任务，理解 `W[X]` 与 `F.cross_entropy` + L2 正则。
5. **`【重点环节 5/5】`** `train_neural_bigram`：体验“清零梯度 → 前向 → 反向 → `no_grad` 更新”的标准训练循环。
