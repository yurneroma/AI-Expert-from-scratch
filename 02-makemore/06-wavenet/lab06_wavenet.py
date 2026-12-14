"""Lab 06: 层次化上下文语言模型（WaveNet-Style Hierarchical Context Model）。

本实验把 Lab 02 中「一次性拍平全部上下文」的扁平 MLP，改造成按二叉树逐层两两合并
相邻字符的层次网络（8 -> 4 -> 2 -> 1），核心组件包括：
  1. `FlattenConsecutive`: 把时间维上相邻的 `group_size` 个位置拼接到通道维；
  2. `HierarchicalBlock`: `FlattenConsecutive -> Linear(bias=False) -> BatchNorm1d -> Tanh`；
  3. `WaveNetNameModel`: 自动按 `log_g(block_size)` 堆叠多层层次块并输出下一字符 logits；
  4. `sample_wavenet`: 安全切换 `eval()` 模式并在结束后恢复原模式的自回归采样器。

直接运行本文件可查看逐层张量形状追踪、快速训练与名字生成演示：
    uv run python 02-makemore/06-wavenet/lab06_wavenet.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

# 本课复用 Lab 04 中支持 3D 输入 (B, T, C) 的自定义 BatchNorm1d。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04-batchnorm"))
from lab04_batchnorm import BatchNorm1d


# ==============================================================================
# 【重点环节 1/4】FlattenConsecutive：把相邻时间步打包进通道维的张量手术
# ==============================================================================
# 扁平 MLP 会把 (B, 8, E) 一步压成 (B, 8*E)，所有位置混在一起。
# FlattenConsecutive(2) 则温和地只合并“相邻的一对”：
#   (B, T, C)  --->  (B, T // 2, C * 2)
# 例如 (1, 4, 3) 经过 FlattenConsecutive(2) 后变成 (1, 2, 6)，
# 第 0 组拼入 [位置0, 位置1]，第 1 组拼入 [位置2, 位置3]，严格保持先后顺序且绝不丢掉 B 维。
class FlattenConsecutive(nn.Module):
  """Concatenate channels from adjacent groups along the time dimension."""

  def __init__(self, group_size: int = 2) -> None:
    super().__init__()
    if group_size < 2:
      raise ValueError("group_size must be at least two")
    self.group_size = group_size

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    """Map (B, T, C) to (B, T/group_size, C*group_size)."""
    if inputs.ndim != 3:
      raise ValueError(
        f"FlattenConsecutive expects a 3-D tensor (B, T, C), got shape {tuple(inputs.shape)}"
      )
    batch_size, time_steps, channels = inputs.shape
    if time_steps % self.group_size != 0:
      raise ValueError(
        f"time dimension {time_steps} must be divisible by group_size={self.group_size}"
      )
    # 注意显式保留 batch_size 维度，即使 batch_size == 1 或新时间步 == 1 也不挤压。
    return inputs.reshape(
      batch_size,
      time_steps // self.group_size,
      channels * self.group_size,
    )


# ==============================================================================
# 【重点环节 2/4】HierarchicalBlock：时间维上的参数共享（1D 卷积视角）+ 3D BatchNorm
# ==============================================================================
# 为什么把 nn.Linear 用在 3D 张量 (B, T', C*g) 上？
# PyTorch 的 nn.Linear 只对最后一维做矩阵乘法，因此同一层的全部 T' 个时间位置会
# **共享同一份权重矩阵**——这在数学上等价于步长等于卷积核宽度的 1D 卷积！
# 同时注意两点：
#   1. Linear 设 bias=False，因为紧随其后的 BatchNorm1d 已经自带可学习平移项 beta；
#   2. BatchNorm1d 对 3D 输入会同时跨 (B, T') 两维统计均值和方差，保证每个通道归一化一致。
class HierarchicalBlock(nn.Module):
  """Group adjacent positions, project channels, normalize, and apply tanh."""

  def __init__(
      self,
      input_channels: int,
      output_channels: int,
      group_size: int = 2,
  ) -> None:
    super().__init__()
    self.flatten = FlattenConsecutive(group_size)
    self.linear = nn.Linear(input_channels * group_size, output_channels, bias=False)
    self.norm = BatchNorm1d(output_channels)
    self.act = nn.Tanh()

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    """Return a sequence with a shorter time axis and output_channels features."""
    x = self.flatten(inputs)
    x = self.linear(x)
    x = self.norm(x)
    return self.act(x)


# ==============================================================================
# 【重点环节 3/4】WaveNetNameModel：二叉树层级校验与 squeeze(1) 的防坑细节
# ==============================================================================
# 当 block_size = group_size^L（例如 8 = 2^3）时，经过 L 个 HierarchicalBlock 后，
# 时间维会从 8 -> 4 -> 2 -> 1，最终得到 (B, 1, H)。
# 致命陷阱：把 (B, 1, H) 变成 (B, H) 时，**必须写 `x.squeeze(1)`，绝对不能写 `x.squeeze()`！**
# 原因：采样生成名字时通常 B=1，张量形状是 (1, 1, H)。如果写 `x.squeeze()`，它会把
# batch 维和时间维一起挤没，变成 1D 张量 (H,)，破坏 `(B, vocab_size)` 的输出契约！
class WaveNetNameModel(nn.Module):
  """Repeated hierarchical blocks followed by a next-token classifier."""

  def __init__(
      self,
      vocab_size: int,
      block_size: int = 8,
      embedding_dim: int = 10,
      hidden_dim: int = 64,
      group_size: int = 2,
  ) -> None:
    super().__init__()
    if group_size < 2:
      raise ValueError("group_size must be at least 2")
    if block_size < group_size:
      raise ValueError(
        f"block_size={block_size} must be at least group_size={group_size}"
      )

    # 校验 block_size 是否恰好是 group_size 的正整数次幂，并计算二叉树层数 L。
    remaining = block_size
    num_levels = 0
    while remaining > 1:
      if remaining % group_size != 0:
        raise ValueError(
          f"block_size={block_size} must be an exact power of group_size={group_size}"
        )
      remaining //= group_size
      num_levels += 1

    self.block_size = block_size
    self.group_size = group_size
    self.embedding = nn.Embedding(vocab_size, embedding_dim)

    blocks: list[nn.Module] = []
    in_channels = embedding_dim
    for _ in range(num_levels):
      blocks.append(HierarchicalBlock(in_channels, hidden_dim, group_size=group_size))
      in_channels = hidden_dim
    self.blocks = nn.ModuleList(blocks)
    self.head = nn.Linear(hidden_dim, vocab_size)

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    """Return logits of shape (batch, vocab_size)."""
    if inputs.ndim != 2 or inputs.shape[1] != self.block_size:
      raise ValueError(
        f"expected inputs of shape (B, {self.block_size}), got {tuple(inputs.shape)}"
      )
    x = self.embedding(inputs)        # (B, block_size, embedding_dim)
    for block in self.blocks:
      x = block(x)                    # 时间维每次除以 group_size，直到 (B, 1, hidden_dim)
    x = x.squeeze(1)                  # 只移除时间维 dim=1，安全保留 B=1 的 batch 维！
    return self.head(x)               # (B, vocab_size)


# ==============================================================================
# 【重点环节 4/4】sample_wavenet：推理时的 eval() 切换与现场恢复
# ==============================================================================
# 采样时每次只喂 1 条上下文（B=1），如果模型还停留在 train() 模式，BatchNorm 会用
# 单条样本算方差（方差为 0，归一化直接崩坏或输出全 0）！
# 因此必须：
#   1. 先记住调用前的模式 `was_training = model.training`；
#   2. 切到 `model.eval()` 改用滑动统计量，并套上 `torch.no_grad()` 省显存提速；
#   3. 用 `try ... finally: model.train(was_training)` 确保无论是否异常都恢复原状态。
def sample_wavenet(
    model: WaveNetNameModel,
    stoi: dict[str, int],
    itos: dict[int, str],
    generator: torch.Generator,
    n_samples: int = 10,
    max_length: int = 30,
) -> list[str]:
  """Generate samples using model.block_size tokens of left context."""
  was_training = model.training
  stop_index = stoi["."]
  device = next(model.parameters()).device

  model.eval()
  try:
    samples: list[str] = []
    with torch.no_grad():
      for _ in range(n_samples):
        context = [stop_index] * model.block_size
        chars: list[str] = []
        for _ in range(max_length):
          x = torch.tensor([context], dtype=torch.long, device=device)  # (1, block_size)
          logits = model(x)                                             # (1, vocab_size)
          probs = torch.softmax(logits, dim=-1)
          next_idx = int(
            torch.multinomial(probs, num_samples=1, generator=generator).item()
          )
          if next_idx == stop_index:
            break
          chars.append(itos[next_idx])
          context = context[1:] + [next_idx]
        samples.append("".join(chars))
    return samples
  finally:
    model.train(was_training)


def _build_dataset(
    words: list[str],
    stoi: dict[str, int],
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """将词表列表展开为 (inputs, targets) 滑动窗口监督样本。"""
  xs: list[list[int]] = []
  ys: list[int] = []
  stop_idx = stoi["."]
  for word in words:
    context = [stop_idx] * block_size
    for ch in word + ".":
      idx = stoi[ch]
      xs.append(context)
      ys.append(idx)
      context = context[1:] + [idx]
  return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def run_demo() -> None:
  """运行快速演示：打印逐层形状追踪、短训一个小型 WaveNet 并生成名字。"""
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from shared.data import load_words

  print("=" * 72)
  print("Lab 06 Demo: WaveNet-Style 层次化上下文模型 (8 -> 4 -> 2 -> 1)")
  print("=" * 72)

  # 1) 逐层形状追踪（直观看到二叉树如何把 8 个字符逐步汇聚成 1 个表示）
  torch.manual_seed(42)
  demo_model = WaveNetNameModel(
    vocab_size=27,
    block_size=8,
    embedding_dim=10,
    hidden_dim=48,
    group_size=2,
  )
  sample_batch = torch.randint(0, 27, (4, 8))
  print("\n[1] 逐层张量形状追踪 (B=4, block_size=8, E=10, H=48, group_size=2):")
  with torch.no_grad():
    x = demo_model.embedding(sample_batch)
    print(f"  input indices   : {tuple(sample_batch.shape)}")
    print(f"  after embedding : {tuple(x.shape)}   (每个位置感受野 = 1 个字符)")
    for level, block in enumerate(demo_model.blocks, start=1):
      x = block(x)
      rf = demo_model.group_size**level
      print(f"  after block {level}   : {tuple(x.shape)}   (每个位置感受野 = {rf} 个字符)")
    x = x.squeeze(1)
    print(f"  after squeeze(1): {tuple(x.shape)}   (安全移除时间维 dim=1)")
    logits = demo_model.head(x)
    print(f"  output logits   : {tuple(logits.shape)}   (预测 27 个字符的概率打分)")

  # 2) 加载名字数据集并划分 train / dev
  words = load_words()
  chars = sorted(set("".join(words)))
  stoi = {".": 0, **{ch: i + 1 for i, ch in enumerate(chars)}}
  itos = {i: ch for ch, i in stoi.items()}

  perm = torch.randperm(len(words), generator=torch.Generator().manual_seed(42)).tolist()
  shuffled = [words[i] for i in perm]
  split = int(0.9 * len(shuffled))
  x_train, y_train = _build_dataset(shuffled[:split], stoi, block_size=8)
  x_dev, y_dev = _build_dataset(shuffled[split:], stoi, block_size=8)

  # 3) 快速 CPU 训练（约 1-2 秒）
  n_params = sum(p.numel() for p in demo_model.parameters())
  print(f"\n[2] 开始快速训练: 参数量 = {n_params:,}, 训练样本 = {len(x_train):,}, 验证样本 = {len(x_dev):,}")
  gen = torch.Generator().manual_seed(42)
  steps = 300
  batch_size = 64
  t0 = time.perf_counter()

  demo_model.train()
  for step in range(1, steps + 1):
    idx = torch.randint(0, len(x_train), (batch_size,), generator=gen)
    logits = demo_model(x_train[idx])
    loss = F.cross_entropy(logits, y_train[idx])

    demo_model.zero_grad(set_to_none=True)
    loss.backward()
    lr = 0.1 if step <= 200 else 0.03
    with torch.no_grad():
      for p in demo_model.parameters():
        p -= lr * p.grad

  elapsed = time.perf_counter() - t0

  # 4) 在 eval() 模式下评估 train / dev NLL（取子集保证评估瞬间完成）
  demo_model.eval()
  with torch.no_grad():
    train_nll = F.cross_entropy(demo_model(x_train[:4096]), y_train[:4096]).item()
    dev_nll = F.cross_entropy(demo_model(x_dev[:4096]), y_dev[:4096]).item()

  print(f"  完成 {steps} 步训练，耗时 {elapsed:.2f}s ({steps / elapsed:.0f} steps/s)")
  print(f"  Train NLL (4096 样本): {train_nll:.4f} | Dev NLL (4096 样本): {dev_nll:.4f}")

  # 5) 采样生成名字
  names = sample_wavenet(
    demo_model,
    stoi=stoi,
    itos=itos,
    generator=torch.Generator().manual_seed(2025),
    n_samples=8,
  )
  print("\n[3] 采样生成的 8 个名字:")
  print("  " + ", ".join(name or "<empty>" for name in names))


if __name__ == "__main__":
  run_demo()
