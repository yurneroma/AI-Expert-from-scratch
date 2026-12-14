"""Lab 03: 初始化与训练诊断工具箱（激活、梯度、参数更新比率与分布图）。

本模块提供 6 个轻量级诊断工具函数，帮助你在只看 loss 之外，直接透视神经网络内部是否健康：
1. recommended_weight_std   —— Kaiming 初始化标准差规则
2. tensor_statistics        —— 张量总体统计量（均值、总体标准差、极值、零占比）
3. tanh_saturation_fraction —— tanh 饱和比例（识别“死亡神经元”）
4. gradient_statistics      —— 逐层参数梯度健康度汇总
5. update_to_data_ratio     —— 参数更新与参数本身尺度的对数比（目标约 -3.0）
6. save_distribution_plot   —— 无头（Headless）保存多组分布直方图

直接运行本文件即可执行对比实验（Naive Init vs Kaiming Init vs Tiny Init）：
    uv run python 02-makemore/03-diagnostics/lab03_diagnostics.py
"""

from __future__ import annotations

import math
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import torch
import torch.nn.functional as F


# =============================================================================
# 【重点环节 1/6】Kaiming 初始化尺度：为什么权重必须除以 sqrt(fan_in)？
# =============================================================================
def recommended_weight_std(fan_in: int, gain: float = 1.0) -> float:
  """Return gain / sqrt(fan_in), validating that fan_in and gain are positive.

  直觉说明：
  当一个神经元对 fan_in 个独立输入做加权求和 z = sum(w_i * x_i) 时，
  如果每个 w_i 和 x_i 的方差都是 1，那么求和后 z 的方差会放大到 fan_in，
  标准差放大到 sqrt(fan_in)。
  为了让输出 z 的标准差保持在合理范围（不随层宽爆炸），权重标准差必须按
  1 / sqrt(fan_in) 缩放；再乘以激活函数对应的增益 gain（tanh 约 5/3），
  即可抵消非线性压缩带来的方差缩小。
  """
  if isinstance(fan_in, bool) or fan_in <= 0:
    raise ValueError(f"fan_in must be a positive integer, got {fan_in!r}")
  if not math.isfinite(gain) or gain <= 0.0:
    raise ValueError(f"gain must be a finite positive number, got {gain!r}")
  return float(gain / math.sqrt(fan_in))


# =============================================================================
# 【重点环节 2/6】张量总体统计量：用数字给每一层做“体检”
# =============================================================================
def tensor_statistics(tensor: torch.Tensor) -> dict[str, float]:
  """Return population statistics as floats; raise ValueError for empty input.

  关键细节：
  - 必须先 .detach()，避免诊断代码意外把统计计算挂进 autograd 计算图。
  - 使用 unbiased=False（总体标准差，除以 N 而不是 N-1），这样即使张量只有
    1 个元素也不会出现 NaN，且与后续 BatchNorm 的定义保持一致。
  """
  if tensor.numel() == 0:
    raise ValueError("tensor must not be empty")

  data = tensor.detach().float()
  return {
      "mean": float(data.mean().item()),
      "std": float(data.std(unbiased=False).item()),
      "min": float(data.min().item()),
      "max": float(data.max().item()),
      "zero_fraction": float((data == 0).float().mean().item()),
  }


# =============================================================================
# 【重点环节 3/6】tanh 饱和率检测：发现“表面在学、实际死机”的神经元
# =============================================================================
def tanh_saturation_fraction(
    activations: torch.Tensor,
    threshold: float = 0.97,
) -> float:
  """Return the fraction of tanh outputs whose absolute value exceeds threshold.

  直觉说明：
  tanh(z) 的导数是 1 - tanh(z)^2。
  当 |tanh(z)| > 0.97 时，导数 1 - 0.97^2 ≈ 0.059，意味着反向传播经过这里时
  梯度会被砍掉 94% 以上；如果某层绝大多数输出都贴近 -1 或 +1，这一层几乎
  收不到梯度，这就是“饱和 / 死亡神经元”。
  """
  if not math.isfinite(threshold) or threshold < 0.0 or threshold >= 1.0:
    raise ValueError(
        f"threshold must satisfy 0 <= threshold < 1, got {threshold!r}"
    )
  if activations.numel() == 0:
    raise ValueError("activations tensor must not be empty")

  saturated = activations.detach().abs() > threshold
  return float(saturated.float().mean().item())


# =============================================================================
# 【重点环节 4/6】梯度健康度汇总：检查反向传播是否畅通无阻
# =============================================================================
def gradient_statistics(
    named_parameters: dict[str, torch.Tensor],
) -> dict[str, dict[str, float]]:
  """Return tensor_statistics for every existing parameter gradient.

  如果某个参数的 .grad 是 None，说明要么还没调用 loss.backward()，
  要么这个参数根本没接入计算图（常见静默 Bug），因此这里直接抛出明确错误。
  """
  summary: dict[str, dict[str, float]] = {}
  for name, parameter in named_parameters.items():
    if parameter.grad is None:
      raise ValueError(
          f"Parameter {name!r} has no grad; run backward() before collecting"
          " gradient statistics."
      )
    summary[name] = tensor_statistics(parameter.grad)
  return summary


# =============================================================================
# 【重点环节 5/6】更新与参数尺度比：判断学习率是否恰到好处
# =============================================================================
def update_to_data_ratio(
    parameter: torch.Tensor,
    learning_rate: float,
    eps: float = 1e-12,
) -> float:
  """Return log10(std(lr * grad) / (std(parameter) + eps)).

  经验法则（Andrej Karpathy / makemore 经典诊断指标）：
  - 约等于 -3.0（即每步更新量约为参数本身尺度的 1/1000）：健康稳健。
  - 远小于 -4.0（如 -5.0）：步子太小，参数几乎不动，训练极慢。
  - 接近 -1.0 或更大：步子太大，参数剧烈震荡，loss 容易发散。
  """
  if parameter.grad is None:
    raise ValueError(
        "parameter must have a grad before computing update_to_data_ratio"
    )

  update = learning_rate * parameter.grad.detach().float()
  data = parameter.detach().float()
  update_std = float(update.std(unbiased=False).item())
  param_std = float(data.std(unbiased=False).item())

  # 当梯度全零导致 update_std == 0 时，用 eps 防止 log10(0) 报错
  numerator = update_std if update_std > 0.0 else eps
  return math.log10(numerator / (param_std + eps))


# =============================================================================
# 【重点环节 6/6】无头绘图：把张量分布直接保存成 PNG 对比图
# =============================================================================
def save_distribution_plot(
    tensors: dict[str, torch.Tensor],
    output_path: str | Path,
    bins: int = 50,
) -> Path:
  """Save overlaid density histograms using headless Agg and return the path.

  为什么不用 plt.figure()？
  在 macOS 或远程服务器环境中，matplotlib 默认可能尝试启动 GUI 后端导致卡死。
  直接使用面向对象的 Figure + FigureCanvasAgg 可以在纯无头模式下稳定保存图片，
  并且不会污染全局 pyplot 状态。
  """
  path = Path(output_path)
  path.parent.mkdir(parents=True, exist_ok=True)

  fig = Figure(figsize=(8.0, 4.5))
  FigureCanvasAgg(fig)
  ax = fig.add_subplot(1, 1, 1)

  for label, tensor in tensors.items():
    values = tensor.detach().cpu().float().reshape(-1).numpy()
    ax.hist(values, bins=bins, density=True, alpha=0.5, label=label)

  ax.set_title("Tensor Value Distributions")
  ax.set_xlabel("Value")
  ax.set_ylabel("Density")
  ax.grid(True, linestyle="--", alpha=0.35)
  if tensors:
    ax.legend()

  fig.tight_layout()
  fig.savefig(path, dpi=150)
  fig.clear()
  return path


# =============================================================================
# 交互演示：同一批数据上对比三种初始化方案（Naive vs Kaiming vs Tiny）
# =============================================================================
def _build_demo_params(
    vocab_size: int,
    block_size: int,
    embedding_dim: int,
    hidden_dim: int,
    hidden_std: float,
    output_std: float,
    output_bias_scale: float,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
  """Create one-hidden-layer character MLP parameters with controlled init."""
  gen = torch.Generator().manual_seed(seed)
  fan_in = block_size * embedding_dim

  emb = torch.randn((vocab_size, embedding_dim), generator=gen)
  w1 = torch.randn((fan_in, hidden_dim), generator=gen) * hidden_std
  b1 = torch.zeros(hidden_dim)
  w2 = torch.randn((hidden_dim, vocab_size), generator=gen) * output_std
  b2 = torch.randn(vocab_size, generator=gen) * output_bias_scale

  params = {"emb": emb, "W1": w1, "b1": b1, "W2": w2, "b2": b2}
  for param in params.values():
    param.requires_grad_(True)
  return params


def run_demo() -> None:
  """Compare Naive, Kaiming, and Tiny initializations on a real MLP batch."""
  vocab_size = 27
  block_size = 3
  embedding_dim = 10
  hidden_dim = 200
  batch_size = 64
  learning_rate = 0.1
  fan_in = block_size * embedding_dim

  # 固定随机种子生成一批字符序列输入 (B=64, T=3) 和目标字符 (B=64,)
  data_gen = torch.Generator().manual_seed(2026)
  xb = torch.randint(0, vocab_size, (batch_size, block_size), generator=data_gen)
  yb = torch.randint(0, vocab_size, (batch_size,), generator=data_gen)

  uniform_loss = math.log(vocab_size)
  print("=" * 72)
  print("Lab 03 诊断演示：Naive Init vs Kaiming Init vs Tiny Init")
  print(f"词表大小 V={vocab_size}，均匀猜测理论初始 Loss = ln({vocab_size}) = {uniform_loss:.4f}")
  print("=" * 72)

  configs = [
      (
          "Naive Init (std=1.0)",
          1.0,
          1.0,
          1.0,
      ),
      (
          "Kaiming Init (tanh 5/3)",
          recommended_weight_std(fan_in, gain=5.0 / 3.0),
          0.01,
          0.0,
      ),
      (
          "Tiny Init (0.01/sqrt)",
          recommended_weight_std(fan_in, gain=0.01),
          0.001,
          0.0,
      ),
  ]

  activations_for_plot: dict[str, torch.Tensor] = {}

  for name, hidden_std, output_std, output_bias_scale in configs:
    params = _build_demo_params(
        vocab_size=vocab_size,
        block_size=block_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        hidden_std=hidden_std,
        output_std=output_std,
        output_bias_scale=output_bias_scale,
    )

    # 前向传播：查表 -> 拼接 -> 线性层 -> tanh -> 输出 logits
    emb_x = params["emb"][xb].reshape(batch_size, fan_in)
    h_preact = emb_x @ params["W1"] + params["b1"]
    h = torch.tanh(h_preact)
    logits = h @ params["W2"] + params["b2"]
    loss = F.cross_entropy(logits, yb)
    loss.backward()

    h_stats = tensor_statistics(h)
    sat = tanh_saturation_fraction(h, threshold=0.97)
    g_stats = gradient_statistics({"W1": params["W1"], "W2": params["W2"]})
    ud_w1 = update_to_data_ratio(params["W1"], learning_rate=learning_rate)
    ud_w2 = update_to_data_ratio(params["W2"], learning_rate=learning_rate)

    activations_for_plot[name] = h.detach()

    print(f"\n[{name}]")
    print(f"  初始 Loss          : {loss.item():.4f}  (理想值 ≈ {uniform_loss:.4f})")
    print(
        f"  tanh 激活均值/标准差: mean={h_stats['mean']:+.4f},"
        f" std={h_stats['std']:.4f}"
    )
    print(f"  tanh 饱和比例(|h|>0.97): {sat * 100:5.1f}%")
    print(
        f"  梯度标准差          : W1.grad.std={g_stats['W1']['std']:.5f},"
        f" W2.grad.std={g_stats['W2']['std']:.5f}"
    )
    print(
        f"  更新/数据比 log10   : W1={ud_w1:+.2f}, W2={ud_w2:+.2f}"
        "  (经验健康区 ≈ -3.0)"
    )

  artifact_path = (
      Path(__file__).resolve().parent / "artifacts" / "init_comparison.png"
  )
  saved = save_distribution_plot(activations_for_plot, artifact_path, bins=50)
  print("\n" + "-" * 72)
  print(f"已保存三种初始化的 tanh 激活分布对比图：{saved}")
  print("-" * 72)


if __name__ == "__main__":
  run_demo()
