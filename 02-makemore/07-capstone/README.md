# Lab 07 - Model Comparison Capstone（结课对照）

## 目标

整理 `02-makemore` 全课程模型结果，完成进入 `03-transformer` 前的结课复盘。本讲不引入新公式，重点放在五个科学实验步骤：

**收齐证据 → 同口径对比 → 受控消融（只改一个变量） → 自动化校验与可复现 → 口头讲清。**

## 快速开始

先阅读讲义 [slides.md](slides.md)（共 14 页，覆盖全课回顾、同口径对比规则、受控消融与通往 Transformer 之路），然后直接运行测试与结课演示脚本：

```bash
# 1. 运行自动化结果校验测试
uv run pytest -q 02-makemore/07-capstone/check_lab07_capstone.py

# 2. 一键运行全课程同口径模型对比 + block_size 受控消融 + 固定种子采样（CPU 约 2-6 秒）
uv run python 02-makemore/07-capstone/lab07_capstone.py
```

## 核心组件（[lab07_capstone.py](lab07_capstone.py)）

- `validate_comparison_rows(rows)`：强制检查 `Count bigram`、`Neural bigram`、`MLP` 三行必修模型齐全、模型名唯一，且 `parameters`、`train_nll`、`dev_nll`、`test_nll`、`training_time` 全部存在、有限且非负。
- `validate_ablation_rows(rows)`：强制检查至少 3 组互不相同的 `setting`、唯一的非空 `independent_variable`、所有行完全一致的非空 `controlled_variables`，以及有限的 `result`。
- `run_demo()`：仅在直接执行脚本时运行（模块导入零副作用），在同一份词级 80/10/10 切分和固定种子下训练评估必修与已实现的选修模型，自动通过上述两项校验并打印对比表与固定种子样本。

## 结课记录与复盘（[notes.md](notes.md)）

1. **主对比表**：记录各模型的参数量、Train/Dev/Test NLL 与训练时间（选修未做时如实标注）。只用 Dev NLL 做决策，Test NLL 只在定稿后查看一次。
2. **受控消融**：固定全部控制变量，只改一个因素（如 `block_size = 1, 2, 3`），保留包括负结果在内的所有设置。
3. **可复现契约**：记录 git commit、Python / PyTorch 版本、设备、数据来源、切分与训练随机种子、超参数与运行命令。
4. **10 分钟口头自测**：不看笔记讲清 Bigram → Neural Bigram → MLP → 初始化动力学（以及已做选修的 BatchNorm / Backprop / WaveNet）。
