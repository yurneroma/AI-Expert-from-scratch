"""Lab 04: 从零实现 BatchNorm1d 与深层 BatchNormMLP。

本模块完整实现：
1. BatchNorm1d  —— 同时支持 2-D (B, C) 与 3-D (B, T, C) 输入的批归一化层，
                   严格区分训练态（batch 统计 + EMA 更新缓冲区）与推理态（使用缓冲区）。
2. BatchNormMLP —— 由 `Linear(bias=False) -> BatchNorm1d -> Tanh` 堆叠而成的深层语言模型 MLP。

直接运行本文件即可观看两个直观对比实验：
- 4 层深 MLP 在糟糕初始化下「无 BN vs 有 BN」的饱和率与训练下降速度对比
- 单样本（B=1）推理时 `train()` 与 `eval()` 模式的经典陷阱演示

    uv run python 02-makemore/04-batchnorm/lab04_batchnorm.py
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


# =============================================================================
# 【重点环节 1/4】BatchNorm1d 的参数 vs 缓冲区：谁要梯度，谁不要梯度？
# =============================================================================
class BatchNorm1d(nn.Module):
  """Normalize the final feature dimension for 2-D (B, C) or 3-D (B, T, C) inputs.

  设计要点：
  - gamma / beta 是 nn.Parameter：通过反向传播学习，让网络在“标准化之后”
    依然能够自由恢复任意均值和方差，不牺牲表达能力。
  - running_mean / running_var 是 buffer（register_buffer）：
    它们随模型一起保存（state_dict）与迁移设备（.to(device)），
    但不参与梯度更新，只在训练前向传播中用指数移动平均（EMA）平滑更新。
  """

  def __init__(
      self,
      num_features: int,
      eps: float = 1e-5,
      momentum: float = 0.1,
  ) -> None:
    super().__init__()
    if isinstance(num_features, bool) or num_features <= 0:
      raise ValueError(
          f"num_features must be a positive integer, got {num_features!r}"
      )
    self.num_features = num_features
    self.eps = eps
    self.momentum = momentum

    # 可学习的缩放（gamma，初始为 1）和平移（beta，初始为 0）
    self.gamma = nn.Parameter(torch.ones(num_features))
    self.beta = nn.Parameter(torch.zeros(num_features))

    # 推理期使用的滑动均值与滑动方差（不接收梯度）
    self.register_buffer("running_mean", torch.zeros(num_features))
    self.register_buffer("running_var", torch.ones(num_features))

  # ===========================================================================
  # 【重点环节 2/4】2-D / 3-D 统计轴 + train() / eval() 双模式切换
  # ===========================================================================
  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    """Support rank 2/3, reject other ranks, and separate train/eval state.

    - 2-D 输入 (B, C)：沿着 dim=0（整个 batch）对每个通道独立求均值和方差。
    - 3-D 输入 (B, T, C)：沿着 dim=(0, 1)（batch 和时间步）对每个通道求均值和方差。
    - 训练模式 self.training=True：用当前 batch 的统计量归一化，并在 torch.no_grad()
      下以 EMA 更新 running_mean / running_var。
    - 推理模式 self.training=False：直接用 running_mean / running_var，绝不修改它们。
    """
    if inputs.ndim not in (2, 3):
      raise ValueError(
          f"BatchNorm1d expects input of rank 2 or 3, got rank {inputs.ndim}"
      )
    if inputs.shape[-1] != self.num_features:
      raise ValueError(
          f"Expected last dimension {self.num_features}, got {inputs.shape[-1]}"
      )

    if self.training:
      reduce_dims: int | tuple[int, int] = 0 if inputs.ndim == 2 else (0, 1)
      # 使用总体方差 unbiased=False，保证归一化后的输出总体方差精确接近 1
      mean = inputs.mean(dim=reduce_dims, keepdim=True)
      var = inputs.var(dim=reduce_dims, unbiased=False, keepdim=True)

      # 滑动统计量只做指数移动平均更新，绝不进入 autograd 计算图
      with torch.no_grad():
        batch_mean = mean.reshape(-1)
        batch_var = var.reshape(-1)
        self.running_mean.mul_(1.0 - self.momentum).add_(
            self.momentum * batch_mean
        )
        self.running_var.mul_(1.0 - self.momentum).add_(
            self.momentum * batch_var
        )
    else:
      mean = self.running_mean
      var = self.running_var

    normalized = (inputs - mean) / torch.sqrt(var + self.eps)
    return normalized * self.gamma + self.beta


# =============================================================================
# 【重点环节 3/4】组装深层 MLP：为什么 Linear 后面接 BN 时要设 bias=False？
# =============================================================================
class BatchNormMLP(nn.Module):
  """Embedding MLP with repeated Linear(bias=False) -> BatchNorm1d -> Tanh blocks.

  为什么隐藏层的 Linear 要写 bias=False？
  因为紧跟其后的 BatchNorm 会先减去当前批次均值：(x + b) - mean(x + b) = x - mean(x)，
  Linear 的偏置 b 会被精确抵消掉，既白占参数又收不到有效梯度！
  真正的偏移职责已经交给 BatchNorm 自己的可学习参数 beta 了。
  """

  def __init__(
      self,
      vocab_size: int,
      block_size: int,
      embedding_dim: int,
      hidden_dims: list[int],
  ) -> None:
    super().__init__()
    if not hidden_dims:
      raise ValueError("hidden_dims must contain at least one hidden layer size")

    self.vocab_size = vocab_size
    self.block_size = block_size
    self.embedding_dim = embedding_dim

    self.embedding = nn.Embedding(vocab_size, embedding_dim)

    blocks: list[nn.Module] = []
    in_dim = block_size * embedding_dim
    for hidden_dim in hidden_dims:
      blocks.append(
          nn.Sequential(
              nn.Linear(in_dim, hidden_dim, bias=False),
              BatchNorm1d(hidden_dim),
              nn.Tanh(),
          )
      )
      in_dim = hidden_dim

    self.blocks = nn.ModuleList(blocks)
    self.head = nn.Linear(in_dim, vocab_size)

  # ===========================================================================
  # 【重点环节 4/4】前向传播：展平上下文维度，同时严格保留 Batch 维度
  # ===========================================================================
  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    """Return logits of shape (batch, vocab_size)."""
    embedded = self.embedding(inputs)  # (B, T, E)
    x = embedded.reshape(inputs.shape[0], -1)  # (B, T * E)，严禁把 B 也展平
    for block in self.blocks:
      x = block(x)
    return self.head(x)  # (B, V)


# =============================================================================
# 交互演示：深层网络有/无 BN 对比 + 单样本 train()/eval() 陷阱现场复现
# =============================================================================
class _PlainMLP(nn.Module):
  """对照组：与 BatchNormMLP 结构相同，但不使用 BatchNorm。"""

  def __init__(
      self,
      vocab_size: int,
      block_size: int,
      embedding_dim: int,
      hidden_dims: list[int],
  ) -> None:
    super().__init__()
    self.embedding = nn.Embedding(vocab_size, embedding_dim)
    layers: list[nn.Module] = []
    in_dim = block_size * embedding_dim
    for hidden_dim in hidden_dims:
      layers.append(nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Tanh()))
      in_dim = hidden_dim
    self.blocks = nn.ModuleList(layers)
    self.head = nn.Linear(in_dim, vocab_size)

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    x = self.embedding(inputs).reshape(inputs.shape[0], -1)
    for block in self.blocks:
      x = block(x)
    return self.head(x)


def _apply_bad_init(model: nn.Module, std: float = 2.0, seed: int = 7) -> None:
  """故意用过大的标准差初始化所有 Linear 权重，模拟糟糕初始化。"""
  gen = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for module in model.modules():
      if isinstance(module, nn.Linear):
        module.weight.copy_(
            torch.randn(module.weight.shape, generator=gen) * std
        )
        if module.bias is not None:
          module.bias.zero_()


def _measure_layer_saturation(
    model: nn.Module, xb: torch.Tensor
) -> list[float]:
  """前向通过每个 block，记录每层 tanh 输出的饱和比例（|h| > 0.97）。"""
  sats: list[float] = []
  with torch.no_grad():
    x = model.embedding(xb).reshape(xb.shape[0], -1)
    for block in model.blocks:
      x = block(x)
      sats.append(float((x.abs() > 0.97).float().mean().item()))
  return sats


def run_demo() -> None:
  """Run a fast CPU demo comparing 4-layer MLP without vs with BatchNorm."""
  vocab_size = 27
  block_size = 3
  embedding_dim = 10
  hidden_dims = [128, 128, 128, 128]
  batch_size = 64
  steps = 40

  # 生成一批固定的合成字符预测任务数据（让第 1 个字符强相关于目标，便于快速观察收敛）
  data_gen = torch.Generator().manual_seed(123)
  xb = torch.randint(0, vocab_size, (batch_size, block_size), generator=data_gen)
  yb = (xb[:, 0] * 3 + xb[:, 1] + 5) % vocab_size

  print("=" * 72)
  print("Lab 04 演示一：4 层深 MLP + 故意糟糕初始化 (std=2.0) —— 无 BN vs 有 BN")
  print("=" * 72)

  models: dict[str, nn.Module] = {
      "无 BatchNorm (_PlainMLP)": _PlainMLP(
          vocab_size, block_size, embedding_dim, hidden_dims
      ),
      "有 BatchNorm (BatchNormMLP)": BatchNormMLP(
          vocab_size, block_size, embedding_dim, hidden_dims
      ),
  }

  for name, model in models.items():
    _apply_bad_init(model, std=2.0, seed=7)
    model.train()
    sats_before = _measure_layer_saturation(model, xb)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    first_loss = 0.0
    last_loss = 0.0
    for step in range(steps):
      optimizer.zero_grad()
      logits = model(xb)
      loss = F.cross_entropy(logits, yb)
      if step == 0:
        first_loss = loss.item()
      loss.backward()
      optimizer.step()
      last_loss = loss.item()

    sat_str = ", ".join(f"L{i+1}:{s*100:4.1f}%" for i, s in enumerate(sats_before))
    print(f"\n[{name}]")
    print(f"  初始各层 tanh 饱和率: {sat_str}")
    print(f"  训练 {steps} 步 Loss 变化: {first_loss:.4f} -> {last_loss:.4f}")

  # 演示二：单样本推理时忘记 .eval() 的经典灾难
  print("\n" + "=" * 72)
  print("Lab 04 演示二：BatchNorm 头号陷阱 —— 单样本 (B=1) 下的 train() vs eval()")
  print("=" * 72)
  bn_model = models["有 BatchNorm (BatchNormMLP)"]
  single_a = xb[0:1]
  single_b = xb[1:2]

  bn_model.train()
  with torch.no_grad():
    logits_train_a = bn_model(single_a)
    logits_train_b = bn_model(single_b)
    diff_train = (logits_train_a - logits_train_b).abs().max().item()

  bn_model.eval()
  with torch.no_grad():
    logits_eval_a = bn_model(single_a)
    logits_eval_b = bn_model(single_b)
    diff_eval = (logits_eval_a - logits_eval_b).abs().max().item()

  print(
      "  train() 模式下输入两个完全不同的单样本，输出最大差异:"
      f" {diff_train:.6f}  <-- 特征被减去自身均值，信号几乎归零！"
  )
  print(
      "  eval()  模式下输入同样的两个单样本，输出最大差异    :"
      f" {diff_eval:.6f}  <-- 使用 running 统计量，保留了样本差异！"
  )
  print("=" * 72)


if __name__ == "__main__":
  run_demo()
