"""Lab 01：计数 Bigram 与单层神经网络 Bigram 语言模型（完整可运行教学版）。

本文件用两种截然不同的方式实现同一个字符级语言模型：
  1. 计数法：统计相邻字符 (当前字符 -> 下一个字符) 的出现次数，平滑后按行归一化。
  2. 神经网络法：把 27x27 的概率表换成 27x27 的可学习权重 W，用交叉熵 + 梯度下降训练。

直接运行本文件即可看到从迷你语料 ("ab", "aa") 到完整英文名字数据集的演示：
  uv run python 02-makemore/01-bigram/lab01_bigram.py
"""

import math

import torch


# 边界符 "." 既是单词的“起点”，也是单词的“终点”。
# 有了它，模型才能同时学会“名字通常以什么字母开头”和“什么时候该停下来”。
BOUNDARY = "."


# =============================================================================
# 【重点环节 1/5】词表构建与计数矩阵：把字符映射为编号，统计所有相邻字符对
# =============================================================================


def build_vocab(words: list[str]) -> tuple[dict[str, int], dict[int, str]]:
  """构建确定性的字符词表，并固定把边界符 '.' 放在 0 号位置。

  约定：
    - stoi["."] == 0
    - 其余字符按字典序排列（例如英文小写字母 a=1, b=2, ..., z=26）
    - itos 是 stoi 的严格逆映射，方便把预测出的编号还原成字符
  """
  chars = {char for word in words for char in word}
  chars.discard(BOUNDARY)
  tokens = [BOUNDARY, *sorted(chars)]
  stoi = {char: index for index, char in enumerate(tokens)}
  return stoi, dict(enumerate(tokens))


def build_bigram_counts(words: list[str], stoi: dict[str, int]) -> torch.Tensor:
  """统计所有相邻字符对，返回形状为 (V, V) 的整数计数矩阵。

  矩阵语义：
    - 第 i 行表示“当前看到的字符是 i”
    - 第 j 列表示“紧接着出现的下一个字符是 j”
    - counts[i, j] 就是组合 (i -> j) 在语料中出现的总次数
  """
  vocab_size = len(stoi)
  boundary_index = stoi[BOUNDARY]

  # 给每个单词首尾都补上边界符 "."，再把相邻字符配对。
  # 例如 "ab" 会拆成 3 对：(. -> a), (a -> b), (b -> .)。
  # 把二维坐标 (current, next_token) 编码成一维整数 current * V + next_token，
  # 就能用 torch.bincount 一次性完成所有计数，比逐个循环加 1 快得多。
  pair_codes = [
    current * vocab_size + next_token
    for word_ids in ([stoi[char] for char in word] for word in words)
    for current, next_token in zip(
      (boundary_index, *word_ids),
      (*word_ids, boundary_index),
    )
  ]

  # minlength=V*V 确保即使某些字符组合一次都没出现，输出矩阵也完整保留 (V, V) 形状。
  return torch.bincount(
    torch.tensor(pair_codes, dtype=torch.int64),
    minlength=vocab_size * vocab_size,
  ).reshape(vocab_size, vocab_size)


# =============================================================================
# 【重点环节 2/5】行归一化与拉普拉斯平滑：把计数矩阵变成条件概率表 P(next | cur)
# =============================================================================


def counts_to_probabilities(
    counts: torch.Tensor,
    smoothing: float = 1.0,
) -> torch.Tensor:
  """对 (V, V) 计数矩阵做拉普拉斯平滑并按行归一化，得到条件概率表。

  为什么要平滑（smoothing > 0）？
    - 如果某个组合在训练集里出现 0 次，直接除以行和会得到概率 0。
    - 后面计算负对数似然 NLL 时要取 -log(p)，一旦遇到 p=0 就会出现 -log(0) = +inf。
    - 给每个格子加上一个小的正数（如 smoothing=1.0），相当于“假装每种组合至少见过 1 次”，
      既消除了零概率，又让模型对未见组合保持一点余地。
  """
  if counts.ndim != 2 or counts.shape[0] != counts.shape[1] or counts.shape[0] == 0:
    raise ValueError("counts must be a non-empty square matrix")
  if not math.isfinite(smoothing) or smoothing < 0:
    raise ValueError("smoothing must be finite and nonnegative")

  # 转成浮点再加平滑项；keepdim=True 让行和保持 (V, 1) 形状，
  # 这样 (V, V) / (V, 1) 才能按“每一行除以自己的行和”正确广播。
  smoothed_counts = counts.to(dtype=torch.get_default_dtype()) + smoothing
  row_totals = smoothed_counts.sum(dim=1, keepdim=True)
  safe_totals = torch.where(row_totals > 0, row_totals, torch.ones_like(row_totals))
  return torch.where(
    row_totals > 0,
    smoothed_counts / safe_totals,
    torch.full_like(smoothed_counts, 1.0 / counts.shape[1]),
  )


# =============================================================================
# 【重点环节 3/5】评估指标 NLL 与自回归采样：给模型打分，并让模型逐字生成名字
# =============================================================================


def average_nll(
    words: list[str],
    probabilities: torch.Tensor,
    stoi: dict[str, int],
) -> float:
  """计算语料上所有 bigram 转移的平均负对数似然（Negative Log-Likelihood）。

  直觉：
    - 模型给真实出现的下一个字符分配的概率 p 越高，-log(p) 越小（p=1 时为 0）。
    - 如果模型完全瞎猜（27 个字符均匀分布 p=1/27），平均 NLL = -log(1/27) = ln(27) ≈ 3.2958。
    - 因此平均 NLL 越低，说明模型对数据的预测越准。
  """
  if not words:
    raise ValueError("words must not be empty")

  vocab_size = probabilities.shape[1]
  boundary_index = stoi[BOUNDARY]
  pair_codes = [
    current * vocab_size + next_token
    for word_ids in ([stoi[char] for char in word] for word in words)
    for current, next_token in zip(
      (boundary_index, *word_ids),
      (*word_ids, boundary_index),
    )
  ]
  pair_indices = torch.tensor(pair_codes, dtype=torch.int64, device=probabilities.device)
  # 把 (V, V) 展平后按一维编码一次性取出每条转移对应的概率，再取 -log 的均值。
  pair_probabilities = probabilities.reshape(-1)[pair_indices]
  return -pair_probabilities.log().mean().item()


def sample_bigram(
    probabilities: torch.Tensor,
    stoi: dict[str, int],
    itos: dict[int, str],
    generator: torch.Generator,
    n_samples: int = 10,
    max_length: int = 30,
) -> list[str]:
  """从边界符 '.' 出发，按概率表逐字符自回归采样生成新名字。

  “自回归（autoregressive）”的意思是：
    这一步抽出的字符，会立刻变成下一步的输入，直到抽到结束符 '.' 或达到长度上限。
  """
  boundary_index = stoi[BOUNDARY]
  words = []

  for _ in range(n_samples):
    current_index = boundary_index
    chars = []

    while len(chars) < max_length:
      # 取出当前字符所在的那一整行概率分布 P(next | current)，按权重随机抽一个下标。
      next_index = int(
        torch.multinomial(
          probabilities[current_index],
          num_samples=1,
          generator=generator,
        ).item(),
      )
      # 抽到边界符 "." 说明模型认为名字已经结束，跳出循环（不把 "." 写进名字）。
      if next_index == boundary_index:
        break

      chars.append(itos[next_index])
      current_index = next_index

    words.append("".join(chars))

  return words


# =============================================================================
# 【重点环节 4/5】把计数问题改写成神经网络：构造样本对 (X, Y) 与交叉熵损失
# =============================================================================


def build_bigram_dataset(
    words: list[str],
    stoi: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
  """把单词列表展开成监督学习样本：inputs (N,) 和 targets (N,)。

  例如 "ab"（.=0, a=1, b=2）会展开成 3 道“看当前字符猜下一个字符”的小题：
    inputs  = [0, 1, 2]   ('.', 'a', 'b')
    targets = [1, 2, 0]   ('a', 'b', '.')
  """
  boundary_index = stoi[BOUNDARY]
  inputs: list[int] = []
  targets: list[int] = []

  for word in words:
    word_ids = [stoi[char] for char in word]
    inputs.extend((boundary_index, *word_ids))
    targets.extend((*word_ids, boundary_index))

  return (
    torch.tensor(inputs, dtype=torch.int64),
    torch.tensor(targets, dtype=torch.int64),
  )


def neural_bigram_loss(
    weights: torch.Tensor,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    regularization: float = 0.0,
) -> torch.Tensor:
  """计算单层神经 bigram 的交叉熵损失（可选 L2 正则化）。

  关键等价关系：
    - 若把输入字符编号 x 写成 one-hot 向量再乘以矩阵 W (V, V)，结果正好就是取出 W 的第 x 行。
    - 所以 logits = weights[inputs] 直接完成前向传播，形状为 (N, V)，省去了构造 one-hot 矩阵。
    - F.cross_entropy 内部会自动做数值稳定的 log_softmax，再取真实目标的负对数均值（即 NLL）。
    - L2 正则项 regularization * mean(W^2) 会把所有权重往 0 拉，效果类似计数法里的平滑项。
  """
  logits = weights[inputs]
  loss = torch.nn.functional.cross_entropy(logits, targets)
  if regularization:
    loss = loss + regularization * weights.square().mean()
  return loss


# =============================================================================
# 【重点环节 5/5】梯度下降训练：让随机初始化的 W 自己学出与计数表一致的概率分布
# =============================================================================


def train_neural_bigram(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    steps: int = 100,
    learning_rate: float = 20.0,
    regularization: float = 0.01,
    seed: int = 2147483647,
) -> tuple[torch.Tensor, list[float]]:
  """用全批量梯度下降训练 (V, V) 权重矩阵 W，返回训练后的权重与每步 loss。"""
  generator = torch.Generator().manual_seed(seed)
  # W 初始为随机高斯数，requires_grad=True 让 PyTorch 自动追踪梯度。
  weights = torch.randn(
    (vocab_size, vocab_size),
    generator=generator,
    requires_grad=True,
  )
  loss_history: list[float] = []

  for _ in range(steps):
    # 1. 清零旧梯度：PyTorch 默认会把新梯度累加到 .grad 上，每步必须先清零。
    if weights.grad is not None:
      weights.grad.zero_()

    # 2. 前向算 loss，3. 反向算梯度 d(loss)/dW。
    loss = neural_bigram_loss(weights, inputs, targets, regularization)
    loss.backward()

    # 4. 在 torch.no_grad() 下更新参数：参数更新本身不需要被记入计算图。
    with torch.no_grad():
      weights -= learning_rate * weights.grad

    loss_history.append(loss.item())

  # 返回脱离计算图的权重矩阵（requires_grad=False），方便后续直接评估与采样。
  return weights.detach(), loss_history


# =============================================================================
# 直接运行本文件时的教学演示（被 import 时不会执行，保证无副作用）
# =============================================================================


def run_demo() -> None:
  """运行完整演示：先看迷你语料手工追踪，再在真实 names.txt 上对比两种模型。"""
  import sys
  from pathlib import Path

  print("=" * 68)
  print("Lab 01 演示：计数 Bigram vs 单层神经网络 Bigram")
  print("=" * 68)

  # --- 第一部分：用只有两个词的迷你语料看清每一步的真实数字 ---
  toy_words = ["ab", "aa"]
  toy_stoi, toy_itos = build_vocab(toy_words)
  toy_counts = build_bigram_counts(toy_words, toy_stoi)
  toy_probs = counts_to_probabilities(toy_counts, smoothing=1.0)
  toy_x, toy_y = build_bigram_dataset(toy_words, toy_stoi)

  print("\n[1] 迷你语料追踪：words =", toy_words)
  print("    词表 stoi =", toy_stoi)
  print("    3x3 计数矩阵 counts (行=当前字符, 列=下一字符):")
  for row_idx, row in enumerate(toy_counts.tolist()):
    print(f"      {toy_itos[row_idx]!r} -> {row}")
  print("    smoothing=1.0 后的概率表:")
  for row_idx, row in enumerate(toy_probs.tolist()):
    formatted = ", ".join(f"{p:.2f}" for p in row)
    print(f"      {toy_itos[row_idx]!r} -> [{formatted}]")
  print(f"    监督样本 X = {toy_x.tolist()}, Y = {toy_y.tolist()}")
  print(
    f"    均匀瞎猜 NLL = ln(3) = {math.log(len(toy_stoi)):.4f}，"
    f"计数模型 NLL = {average_nll(toy_words, toy_probs, toy_stoi):.4f}",
  )

  # --- 第二部分：在真实英文名字数据集上对比计数模型与神经网络模型 ---
  project_dir = Path(__file__).resolve().parents[1]
  sys.path.insert(0, str(project_dir / "shared"))
  from data import load_words

  words = load_words()
  stoi, itos = build_vocab(words)
  vocab_size = len(stoi)
  counts = build_bigram_counts(words, stoi)
  inputs, targets = build_bigram_dataset(words, stoi)

  print(f"\n[2] 真实数据集：{len(words):,} 个名字，词表大小 V = {vocab_size}，共 {len(inputs):,} 条转移")
  print(f"    均匀瞎猜基线 NLL = ln({vocab_size}) = {math.log(vocab_size):.4f}")

  for smoothing in (0.1, 1.0, 10.0):
    probs = counts_to_probabilities(counts, smoothing=smoothing)
    nll = average_nll(words, probs, stoi)
    print(f"    计数 Bigram (smoothing={smoothing:>4.1f}) : NLL = {nll:.4f}")

  count_probs = counts_to_probabilities(counts, smoothing=1.0)
  count_samples = sample_bigram(
    count_probs,
    stoi,
    itos,
    torch.Generator().manual_seed(2147483647),
    n_samples=8,
  )

  weights, history = train_neural_bigram(
    inputs,
    targets,
    vocab_size=vocab_size,
    steps=100,
    learning_rate=20.0,
    regularization=0.01,
    seed=2147483647,
  )
  neural_probs = torch.softmax(weights, dim=1)
  neural_nll = average_nll(words, neural_probs, stoi)
  neural_samples = sample_bigram(
    neural_probs,
    stoi,
    itos,
    torch.Generator().manual_seed(2147483647),
    n_samples=8,
  )

  print(
    f"    神经 Bigram (100步训练)      : 初始 loss = {history[0]:.4f} -> "
    f"最终 loss = {history[-1]:.4f}，纯 NLL = {neural_nll:.4f}",
  )
  print("\n[3] 采样对比（两种方法学到几乎相同的概率表）：")
  print("    计数模型生成:", ", ".join(count_samples))
  print("    神经模型生成:", ", ".join(neural_samples))


if __name__ == "__main__":
  run_demo()
