"""Lab 02：固定上下文 MLP 字符级语言模型（Bengio 2003 核心结构，完整可运行教学版）。

本文件把上一课“只看 1 个字符”的 Bigram 升级为“看最近 T 个字符”的两层神经网络：
  1. 先按完整名字切分 train / dev / test，避免验证集泄漏。
  2. 用滑动窗口把每个名字展开成 (context, next_char) 样本对。
  3. 用可学习的字符向量表 C（Embedding）+ 两层 MLP 预测下一个字符的分数（logits）。
  4. 用 mini-batch 梯度下降训练，并对比 train / dev NLL 与采样结果。

直接运行本文件即可看到迷你追踪 + 真实名字数据集训练演示：
  uv run python 02-makemore/02-mlp/lab02_mlp.py
"""

from collections.abc import Sequence
import math
import random

import torch
import torch.nn.functional as F


Parameters = dict[str, torch.Tensor]


# =============================================================================
# 【重点环节 1/6】按完整名字切分 train / dev / test：防止验证集数据泄漏
# =============================================================================


def split_words(
    words: Sequence[str],
    seed: int = 42,
    train_fraction: float = 0.8,
    dev_fraction: float = 0.1,
) -> tuple[list[str], list[str], list[str]]:
  """按完整名字可复现地打乱并切分为互不相交的 train / dev / test 三份。

  为什么必须先切“完整名字”，而不是先把所有滑动窗口样本展开后再随机切？
    - 同一个名字（如 "emma"）会展开出多条高度重叠的样本。
    - 若展开后再随机分，训练集和验证集就会共享同一个名字的不同片段，
      验证集测出来的就不再是“面对没见过的新名字时的泛化能力”。
  """
  if (
    not math.isfinite(train_fraction)
    or not math.isfinite(dev_fraction)
    or train_fraction < 0.0
    or dev_fraction < 0.0
    or train_fraction + dev_fraction >= 1.0
  ):
    raise ValueError(
      "train_fraction and dev_fraction must be finite, nonnegative, and sum to < 1.0",
    )

  # 复制一份再打乱，绝不原地修改调用方传入的 words 列表。
  shuffled = list(words)
  # 使用局部 random.Random(seed)，保证相同 seed 始终得到一模一样的划分，且不污染全局随机状态。
  random.Random(seed).shuffle(shuffled)

  total = len(shuffled)
  train_end = int(total * train_fraction)
  dev_end = train_end + int(total * dev_fraction)
  return shuffled[:train_end], shuffled[train_end:dev_end], shuffled[dev_end:]


# =============================================================================
# 【重点环节 2/6】滑动窗口构造样本 (X, Y)：让模型一次看见最近 T 个字符
# =============================================================================


def build_context_dataset(
    words: Sequence[str],
    stoi: dict[str, int],
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """把名字列表展开为上下文矩阵 X (N, block_size) 和目标向量 Y (N,)。

  以名字 "ab"、block_size=2、词表 {'.': 0, 'a': 1, 'b': 2} 为例：
    初始窗口 [0, 0] ("..") -> 目标 1 ('a')
    滑动后   [0, 1] (".a") -> 目标 2 ('b')
    滑动后   [1, 2] ("ab") -> 目标 0 ('.')  <- 教会模型“名字在这里结束”
  """
  boundary_index = stoi["."]
  xs: list[list[int]] = []
  ys: list[int] = []

  for word in words:
    # 每个名字都独立从一串边界符 "." 开始，绝不把上一个名字的结尾串到下一个名字里。
    context = [boundary_index] * block_size
    for char in word:
      target_index = stoi[char]
      xs.append(context.copy())
      ys.append(target_index)
      # 窗口整体左移一格：丢掉最旧的字符，把刚刚看到的真实字符补到最右边。
      context = context[1:] + [target_index]

    # 名字所有字符走完后，必须再记一条目标为 "." 的样本，模型才能学会“何时停止”。
    xs.append(context.copy())
    ys.append(boundary_index)

  inputs = torch.tensor(xs, dtype=torch.int64).reshape(-1, block_size)
  targets = torch.tensor(ys, dtype=torch.int64)
  return inputs, targets


# =============================================================================
# 【重点环节 3/6】参数初始化与叶子张量：构建 C、W1、b1、W2、b2
# =============================================================================


def initialize_parameters(
    vocab_size: int,
    block_size: int,
    embedding_dim: int,
    hidden_dim: int,
    seed: int = 2147483647,
) -> Parameters:
  """按固定顺序创建并返回模型的 5 个可学习叶子张量。

  张量形状一览（V=词表大小, T=窗口长度, E=嵌入维度, H=隐藏层宽度）：
    - C  : (V, E)       字符向量表，每个字符对应一行可学习向量
    - W1 : (T*E, H)     第一层权重；用 Kaiming 比例 (5/3)/sqrt(T*E) 缩放，防止 tanh 过早饱和
    - b1 : (H,)         第一层偏置，初始化为 0
    - W2 : (H, V)       输出层权重；乘 0.01 让初始 logits 接近 0，初始 loss 接近 ln(V)
    - b2 : (V,)         输出层偏置，初始化为 0
  """
  generator = torch.Generator().manual_seed(seed)
  fan_in = block_size * embedding_dim

  # 重要避坑：必须先完成随机采样与乘法缩放，最后再调用 .requires_grad_()。
  # 如果写成 torch.randn(..., requires_grad=True) * 0.01，乘完后得到的是中间计算节点，
  # 不再是叶子张量（is_leaf=False），反向传播后 .grad 会是 None！
  c_table = torch.randn((vocab_size, embedding_dim), generator=generator)
  w1 = torch.randn((fan_in, hidden_dim), generator=generator) * ((5.0 / 3.0) / math.sqrt(fan_in))
  b1 = torch.zeros(hidden_dim)
  w2 = torch.randn((hidden_dim, vocab_size), generator=generator) * 0.01
  b2 = torch.zeros(vocab_size)

  parameters: Parameters = {
    "C": c_table,
    "W1": w1,
    "b1": b1,
    "W2": w2,
    "b2": b2,
  }
  for parameter in parameters.values():
    parameter.requires_grad_()

  return parameters


# =============================================================================
# 【重点环节 4/6】MLP 前向传播与 NLL 评估：查表 → 拼接 → tanh → 输出原始分数
# =============================================================================


def mlp_logits(parameters: Parameters, inputs: torch.Tensor) -> torch.Tensor:
  """执行完整前向传播，返回形状始终为 (B, V) 的原始分数（logits）。

  形状流转（哪怕 B=1，也必须保留第 0 维 batch）：
    inputs  : (B, T)      每行是一条长度为 T 的字符编号窗口
    emb     : (B, T, E)   按编号查表 C[inputs]，每个字符换成它的 E 维向量
    embcat  : (B, T*E)    按顺序拼平 T 个向量，严格保留“谁在前、谁在后”的位置信息
    h       : (B, H)      线性变换 + tanh 非线性，学习多个字符的组合规律
    logits  : (B, V)      给词表里每个候选字符打分（注意：这里不做 softmax！）
  """
  emb = parameters["C"][inputs]
  embcat = emb.reshape(inputs.shape[0], -1)
  hidden = torch.tanh(embcat @ parameters["W1"] + parameters["b1"])
  return hidden @ parameters["W2"] + parameters["b2"]


def evaluate_mlp_loss(
    parameters: Parameters,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
  """在无梯度模式下评估平均交叉熵（NLL），返回纯 Python float。"""
  # 评估只看分数，不需要构建反向传播计算图，用 torch.no_grad() 省内存又加速。
  with torch.no_grad():
    logits = mlp_logits(parameters, inputs)
    return float(F.cross_entropy(logits, targets).item())


# =============================================================================
# 【重点环节 5/6】Mini-batch SGD 训练循环：小步快跑、清零梯度、无梯度更新
# =============================================================================


def train_mlp(
    parameters: Parameters,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    steps: int = 1_000,
    batch_size: int = 32,
    learning_rate: float = 0.1,
    seed: int = 42,
) -> list[float]:
  """用可复现的 mini-batch 梯度下降原地更新参数，返回每步的标量 loss 列表。

  为什么每次只抽 batch_size 条样本，而不是算全部样本？
    - 训练集有十几万条样本，每步全量计算太慢；
    - 每次抽一小批（如 32 或 64 条）算出近似梯度，虽然单步 loss 会上下抖动，
      但单位时间内能更新更多次，整体收敛快得多。
  """
  generator = torch.Generator().manual_seed(seed)
  num_examples = inputs.shape[0]
  loss_history: list[float] = []

  for _ in range(steps):
    # 1. 随机抽取一小批样本下标，取出对应的题目 xb (B, T) 与答案 yb (B,)。
    batch_indices = torch.randint(0, num_examples, (batch_size,), generator=generator)
    xb = inputs[batch_indices]
    yb = targets[batch_indices]

    # 2. 清空所有参数的旧梯度（不清零会导致新旧梯度累加，更新方向跑偏）。
    for parameter in parameters.values():
      parameter.grad = None

    # 3. 前向算 logits 与交叉熵 loss，4. 反向传播计算每个参数的梯度。
    logits = mlp_logits(parameters, xb)
    loss = F.cross_entropy(logits, yb)
    loss.backward()

    # 5. 在 torch.no_grad() 里沿梯度反方向迈出一小步。
    with torch.no_grad():
      for parameter in parameters.values():
        parameter -= learning_rate * parameter.grad

    loss_history.append(float(loss.item()))

  return loss_history


# =============================================================================
# 【重点环节 6/6】自回归滑动窗口采样：把刚猜出的字符滑进窗口继续猜下一个
# =============================================================================


def sample_mlp(
    parameters: Parameters,
    stoi: dict[str, int],
    itos: dict[int, str],
    block_size: int,
    generator: torch.Generator,
    n_samples: int = 10,
    max_length: int = 30,
) -> list[str]:
  """使用训练好的 MLP 逐字符自回归生成新名字。

  采样必须严格复用造数据时的窗口规则：
    - 开头是 block_size 个边界符 '.'
    - 每次把 logits 经 softmax 转成概率，再用传入的 generator 抽样（不要重设 seed）
    - 抽到 '.' 就停止；否则把新字符滑进窗口最右边，丢掉最左边一格
  """
  boundary_index = stoi["."]
  samples: list[str] = []

  for _ in range(n_samples):
    context = [boundary_index] * block_size
    chars: list[str] = []

    while len(chars) < max_length:
      # 构造形状为 (1, T) 的单样本输入，保留 batch 维。
      context_tensor = torch.tensor([context], dtype=torch.int64)
      with torch.no_grad():
        logits = mlp_logits(parameters, context_tensor)
        probs = F.softmax(logits, dim=1)

      next_index = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
      if next_index == boundary_index:
        break

      chars.append(itos[next_index])
      context = context[1:] + [next_index]

    samples.append("".join(chars))

  return samples


# =============================================================================
# 直接运行本文件时的教学演示（被 import 时不会执行，保证无副作用）
# =============================================================================


def run_demo() -> None:
  """运行完整演示：先看迷你语料 'ab' 的形状流转，再在真实 names.txt 上训练与采样。"""
  import sys
  from pathlib import Path

  print("=" * 68)
  print("Lab 02 演示：固定上下文 MLP 字符级语言模型 (Bengio 2003)")
  print("=" * 68)

  # --- 第一部分：用 "ab" (T=2, E=2, H=4, V=3) 走一遍完整的数据与形状链 ---
  toy_stoi = {".": 0, "a": 1, "b": 2}
  toy_x, toy_y = build_context_dataset(["ab"], toy_stoi, block_size=2)
  toy_params = initialize_parameters(
    vocab_size=3,
    block_size=2,
    embedding_dim=2,
    hidden_dim=4,
    seed=1,
  )
  toy_logits = mlp_logits(toy_params, toy_x)

  print("\n[1] 迷你语料 'ab' 追踪 (block_size=2, E=2, H=4, V=3):")
  print("    滑动窗口 X =", toy_x.tolist(), " -> shape", tuple(toy_x.shape))
  print("    预测目标 Y =", toy_y.tolist(), "       -> shape", tuple(toy_y.shape))
  print(
    f"    形状链: X {tuple(toy_x.shape)} -> C[X] {(toy_x.shape[0], toy_x.shape[1], 2)} "
    f"-> concat {(toy_x.shape[0], 4)} -> hidden {(toy_x.shape[0], 4)} "
    f"-> logits {tuple(toy_logits.shape)}",
  )

  # --- 第二部分：在真实英文名字数据集上训练 MLP，观察 train/dev NLL 与生成效果 ---
  project_dir = Path(__file__).resolve().parents[1]
  sys.path.insert(0, str(project_dir / "shared"))
  from data import load_words

  words = load_words()
  chars = sorted({char for word in words for char in word})
  tokens = [".", *chars]
  stoi = {char: idx for idx, char in enumerate(tokens)}
  itos = dict(enumerate(tokens))
  vocab_size = len(tokens)

  train_words, dev_words, test_words = split_words(words, seed=42)
  block_size = 3
  x_train, y_train = build_context_dataset(train_words, stoi, block_size)
  x_dev, y_dev = build_context_dataset(dev_words, stoi, block_size)

  params = initialize_parameters(
    vocab_size=vocab_size,
    block_size=block_size,
    embedding_dim=10,
    hidden_dim=200,
    seed=2147483647,
  )
  total_params = sum(p.numel() for p in params.values())

  init_train = evaluate_mlp_loss(params, x_train, y_train)
  init_dev = evaluate_mlp_loss(params, x_dev, y_dev)

  print(
    f"\n[2] 真实数据集切分: train={len(train_words):,} 词 ({len(x_train):,} 样本), "
    f"dev={len(dev_words):,} 词 ({len(x_dev):,} 样本), test={len(test_words):,} 词",
  )
  print(f"    模型结构: T={block_size}, E=10, H=200, V={vocab_size}（共 {total_params:,} 个参数）")
  print(
    f"    训练前  : train NLL = {init_train:.4f}, dev NLL = {init_dev:.4f} "
    f"(均匀基线 ln(27) = {math.log(vocab_size):.4f})",
  )

  history = train_mlp(
    params,
    x_train,
    y_train,
    steps=2_000,
    batch_size=64,
    learning_rate=0.1,
    seed=42,
  )
  final_train = evaluate_mlp_loss(params, x_train, y_train)
  final_dev = evaluate_mlp_loss(params, x_dev, y_dev)

  print(
    f"    2000步后: train NLL = {final_train:.4f}, dev NLL = {final_dev:.4f} "
    f"(最后 batch loss = {history[-1]:.4f})",
  )

  samples = sample_mlp(
    params,
    stoi,
    itos,
    block_size=block_size,
    generator=torch.Generator().manual_seed(2147483647),
    n_samples=10,
  )
  print("\n[3] 采样生成的 10 个新名字：")
  print("   ", ", ".join(samples))


if __name__ == "__main__":
  run_demo()
