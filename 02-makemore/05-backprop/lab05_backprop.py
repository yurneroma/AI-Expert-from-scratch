"""Lab 05: 手写反向传播（Manual Backpropagation）完整实现与验证。

本实验把一个完整的微型神经网络：
    Embedding -> Reshape -> Linear -> BatchNorm -> Tanh -> Linear -> CrossEntropy
的前向计算图拆开到基础张量操作，然后**完全不调用 `loss.backward()` 或 `autograd.grad`**，
纯手工反向推导出每一个中间张量和所有 7 个可训练参数的梯度，并用 float64 与 PyTorch
autograd 对齐到 ~1e-16 级别的精度。

直接运行本文件即可查看完整的「手写梯度 vs Autograd」精度对照表：
    uv run python 02-makemore/05-backprop/lab05_backprop.py
"""

from __future__ import annotations

import torch


Parameters = dict[str, torch.Tensor]


# ==============================================================================
# 【重点环节 1/5】float64 参数初始化：为什么手写梯度验证要用双精度？
# ==============================================================================
# 平时训练模型用 float32（约 7 位有效数字），舍入误差在 1e-6 左右，容易掩盖推导中的
# 小系数错误（例如 1/N 与 1/(N-1) 的细微差别）。验证手写反向传播时改用 float64
# （约 16 位有效数字），如果公式完全正确，手写梯度与 autograd 的误差会落到 ~1e-16。
def initialize_backprop_parameters(
    vocab_size: int,
    block_size: int,
    embedding_dim: int,
    hidden_dim: int,
    seed: int = 42,
) -> Parameters:
  """Create a reproducible parameter set used by the forward/backward lab."""
  generator = torch.Generator().manual_seed(seed)
  dtype = torch.float64
  parameters = {
    "C": torch.randn((vocab_size, embedding_dim), generator=generator, dtype=dtype),
    "W1": torch.randn(
      (block_size * embedding_dim, hidden_dim), generator=generator, dtype=dtype
    ) * ((5 / 3) / (block_size * embedding_dim) ** 0.5),
    "b1": torch.randn(hidden_dim, generator=generator, dtype=dtype) * 0.01,
    "bngain": torch.ones((1, hidden_dim), dtype=dtype),
    "bnbias": torch.zeros((1, hidden_dim), dtype=dtype),
    "W2": torch.randn(
      (hidden_dim, vocab_size), generator=generator, dtype=dtype
    ) * 0.1,
    "b2": torch.randn(vocab_size, generator=generator, dtype=dtype) * 0.1,
  }
  for parameter in parameters.values():
    parameter.requires_grad_()
  return parameters


# ==============================================================================
# 【重点环节 2/5】显式前向计算图与中间缓存（Cache）
# ==============================================================================
# 反向传播需要用到前向计算时留下的中间结果（比如 tanh 的输出 h、BatchNorm 的 bndiff
# 与 bnvar_inv）。这里故意把 BatchNorm 拆成 7 个基础步骤，让每一条分支都清晰可见。
# 注意：这里使用的是总体方差 bnvar = bndiff2.mean(dim=0, keepdim=True)（除以 B，
# 而非 Bessel 修正的 B-1），手写反向时必须严格与前向的 1/B 保持一致。
def forward_loss(
    parameters: Parameters,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Run an explicit primitive-level forward pass and return its cache."""
  C = parameters["C"]
  W1, b1 = parameters["W1"], parameters["b1"]
  bngain, bnbias = parameters["bngain"], parameters["bnbias"]
  W2, b2 = parameters["W2"], parameters["b2"]

  emb = C[inputs]                                  # (B, T, E)
  embcat = emb.reshape(emb.shape[0], -1)           # (B, T*E)
  hprebn = embcat @ W1 + b1                        # (B, H)
  bnmean = hprebn.mean(dim=0, keepdim=True)        # (1, H)
  bndiff = hprebn - bnmean                         # (B, H)
  bndiff2 = bndiff**2                              # (B, H)
  bnvar = bndiff2.mean(dim=0, keepdim=True)        # (1, H)  总体方差 (1/B)
  bnvar_inv = (bnvar + eps) ** -0.5                # (1, H)
  bnraw = bndiff * bnvar_inv                       # (B, H)
  hpreact = bngain * bnraw + bnbias                # (B, H)
  h = torch.tanh(hpreact)                          # (B, H)
  logits = h @ W2 + b2                             # (B, V)
  log_probs = torch.log_softmax(logits, dim=1)     # (B, V)
  loss = -log_probs[torch.arange(inputs.shape[0]), targets].mean()

  cache = {
    "inputs": inputs,
    "targets": targets,
    "emb": emb,
    "embcat": embcat,
    "hprebn": hprebn,
    "bnmean": bnmean,
    "bndiff": bndiff,
    "bndiff2": bndiff2,
    "bnvar": bnvar,
    "bnvar_inv": bnvar_inv,
    "bnraw": bnraw,
    "hpreact": hpreact,
    "h": h,
    "logits": logits,
    "log_probs": log_probs,
    "eps": torch.tensor(eps, dtype=hprebn.dtype),
  }
  return loss, cache


def manual_backward(
    parameters: Parameters,
    cache: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
  """Return gradients for intermediates and every parameter.

  Required parameter keys are ``C``, ``W1``, ``b1``, ``bngain``, ``bnbias``,
  ``W2``, and ``b2``. Public milestones also inspect ``logits``, ``h``,
  ``hpreact``, ``bnraw``, and ``hprebn`` gradients.
  """
  # 用 torch.no_grad() 包裹整个手写反向过程，确保：
  # 1) 完全不构建任何 autograd 计算图；
  # 2) 返回的所有梯度张量天然是 detached 状态。
  with torch.no_grad():
    C = parameters["C"]
    W1 = parameters["W1"]
    bngain = parameters["bngain"]
    W2 = parameters["W2"]

    inputs = cache["inputs"]
    targets = cache["targets"]
    emb = cache["emb"]
    embcat = cache["embcat"]
    hprebn = cache["hprebn"]
    bndiff = cache["bndiff"]
    bndiff2 = cache["bndiff2"]
    bnvar = cache["bnvar"]
    bnvar_inv = cache["bnvar_inv"]
    bnraw = cache["bnraw"]
    h = cache["h"]
    logits = cache["logits"]
    eps = cache["eps"]

    batch_size = inputs.shape[0]

    # ==========================================================================
    # 【重点环节 3/5】输出层反向：CrossEntropy+Softmax、线性层与 Tanh
    # ==========================================================================
    # 1) CrossEntropy + Softmax 合并求导：
    #    前向：probs = softmax(logits), loss = -mean(log(probs[i, y_i]))
    #    反向：dlogits = (probs - one_hot(targets)) / B
    #    直觉：预测概率 p 越高、但不是正确答案的位置，梯度为正（往下压）；
    #          正确答案位置减去 1，梯度为负（往上推）。
    dlogits = torch.softmax(logits, dim=1)
    dlogits[torch.arange(batch_size), targets] -= 1.0
    dlogits /= batch_size

    # 2) 输出线性层 logits = h @ W2 + b2：
    #    利用「黄金形状法则」（dX 必须和 X 形状完全相同）直接拼出矩阵乘法顺序：
    #    - dh  需要 (B, H) = (B, V) @ (V, H) -> dlogits @ W2.T
    #    - dW2 需要 (H, V) = (H, B) @ (B, V) -> h.T @ dlogits
    #    - db2 需要 (V,)   = 对广播的 batch 维求和 -> dlogits.sum(dim=0)
    dh = dlogits @ W2.T
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(dim=0)

    # 3) 激活函数 h = tanh(hpreact)：
    #    局部导数 d(tanh(x))/dx = 1 - tanh(x)^2 = 1 - h^2
    dhpreact = (1.0 - h**2) * dh

    # ==========================================================================
    # 【重点环节 4/5】BatchNorm 反向：广播归约（sum）与双分支梯度汇聚（+）
    # ==========================================================================
    # 4) 仿射缩放平移 hpreact = bngain * bnraw + bnbias：
    #    bngain 和 bnbias 的形状是 (1, H)，前向沿 dim=0 广播到 (B, H)，
    #    因此反向必须沿 dim=0 求和并保留 keepdim=True，恢复 (1, H)。
    dbngain = (bnraw * dhpreact).sum(dim=0, keepdim=True)
    dbnbias = dhpreact.sum(dim=0, keepdim=True)
    dbnraw = bngain * dhpreact

    # 5) 归一化 bnraw = bndiff * bnvar_inv：
    #    注意！bndiff 在前向被用了两次：
    #      路径 A：直接乘 bnvar_inv 得到 bnraw
    #      路径 B：平方 -> 求方差 bnvar -> 开方倒数 bnvar_inv -> 乘进 bnraw
    #    多变量链式法则规定：一个节点分叉出多条路径，反向时必须把所有路径的梯度相加！
    dbnvar_inv = (bndiff * dbnraw).sum(dim=0, keepdim=True)
    dbndiff_path_a = bnvar_inv * dbnraw

    # 沿路径 B 一步步倒推回 bndiff：
    #   bnvar_inv = (bnvar + eps)^(-0.5)  ==>  d/d(bnvar) = -0.5 * (bnvar + eps)^(-1.5)
    dbnvar = (-0.5 * (bnvar + eps) ** -1.5) * dbnvar_inv
    #   bnvar = mean(bndiff2, dim=0)      ==>  每个样本分摊 1/B 的上游梯度
    dbndiff2 = (1.0 / batch_size) * torch.ones_like(bndiff2) * dbnvar
    #   bndiff2 = bndiff^2                ==>  局部导数为 2 * bndiff
    dbndiff_path_b = (2.0 * bndiff) * dbndiff2

    # 汇聚 bndiff 的两条路径梯度
    dbndiff = dbndiff_path_a + dbndiff_path_b

    # 6) 去均值 bndiff = hprebn - bnmean，其中 bnmean = mean(hprebn, dim=0)：
    #    hprebn 同样有两条路径流向 loss（直接减、以及通过 bnmean 被减），再次相加！
    dhprebn_path_a = dbndiff
    dbnmean = (-dbndiff).sum(dim=0, keepdim=True)
    dhprebn_path_b = (1.0 / batch_size) * torch.ones_like(hprebn) * dbnmean
    dhprebn = dhprebn_path_a + dhprebn_path_b

    # ==========================================================================
    # 【重点环节 5/5】输入层反向：Linear、Reshape 与 Embedding 重复索引累加
    # ==========================================================================
    # 7) 第一层线性变换 hprebn = embcat @ W1 + b1：
    dembcat = dhprebn @ W1.T
    dW1 = embcat.T @ dhprebn
    db1 = dhprebn.sum(dim=0)

    # 8) Reshape 反向：前向把 (B, T, E) 拍平成 (B, T*E)，反向原样捏回 (B, T, E)
    demb = dembcat.reshape(emb.shape)

    # 9) Embedding 查表 emb = C[inputs]：
    #    同一个字符 ID 可能在一个 batch 里出现多次（例如第 0 行和第 2 行都查了 token 0）。
    #    绝对不能用 `dC[inputs] = demb`（覆盖赋值会丢掉重复出现的梯度！），
    #    必须用 `index_add_` 把所有命中的位置梯度累加到对应的词向量行上。
    dC = torch.zeros_like(C)
    dC.index_add_(0, inputs.reshape(-1), demb.reshape(-1, C.shape[1]))

    return {
      # 中间张量梯度（供逐段校验）
      "logits": dlogits.detach(),
      "h": dh.detach(),
      "hpreact": dhpreact.detach(),
      "bnraw": dbnraw.detach(),
      "hprebn": dhprebn.detach(),
      "embcat": dembcat.detach(),
      "emb": demb.detach(),
      # 全部 7 个可训练参数梯度
      "C": dC.detach(),
      "W1": dW1.detach(),
      "b1": db1.detach(),
      "bngain": dbngain.detach(),
      "bnbias": dbnbias.detach(),
      "W2": dW2.detach(),
      "b2": db2.detach(),
    }


def compare_gradients(
    manual: dict[str, torch.Tensor],
    parameters: Parameters,
    atol: float = 1e-9,
    rtol: float = 1e-7,
) -> dict[str, dict[str, float | bool]]:
  """Compare manual parameter gradients with populated autograd gradients."""
  report: dict[str, dict[str, float | bool]] = {}
  for name, parameter in parameters.items():
    if parameter.grad is None:
      raise ValueError(
        f"parameter {name!r} has no autograd gradient; call loss.backward() first"
      )
    if name not in manual:
      raise KeyError(f"manual gradients missing parameter {name!r}")

    ref = parameter.grad.detach()
    est = manual[name].detach()
    if est.shape != ref.shape:
      raise ValueError(
        f"shape mismatch for {name!r}: manual={tuple(est.shape)}, "
        f"autograd={tuple(ref.shape)}"
      )

    max_abs_error = float((est - ref).abs().max().item())
    ref_scale = float(ref.abs().max().item())
    relative_error = max_abs_error / max(ref_scale, 1e-12)
    report[name] = {
      "close": bool(torch.allclose(est, ref, atol=atol, rtol=rtol)),
      "exact": bool(torch.equal(est, ref)),
      "max_abs_error": max_abs_error,
      "relative_error": relative_error,
    }
  return report


def run_demo() -> None:
  """运行快速演示：打印手写梯度与 PyTorch Autograd 的逐项精度对照表。"""
  print("=" * 72)
  print("Lab 05 Demo: 手写反向传播 (Manual Backprop) vs PyTorch Autograd (float64)")
  print("=" * 72)

  parameters = initialize_backprop_parameters(
    vocab_size=27,
    block_size=3,
    embedding_dim=10,
    hidden_dim=64,
    seed=42,
  )
  gen = torch.Generator().manual_seed(42)
  inputs = torch.randint(0, 27, (32, 3), generator=gen)
  targets = torch.randint(0, 27, (32,), generator=gen)

  # 1) 前向计算 + 用 PyTorch Autograd 计算标准参考梯度
  loss, cache = forward_loss(parameters, inputs, targets)
  for tensor in cache.values():
    if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
      tensor.retain_grad()
  loss.backward()

  # 2) 纯手写反向传播（完全不调用 autograd）
  manual = manual_backward(parameters, cache)
  report = compare_gradients(manual, parameters)

  print(f"Batch size = {inputs.shape[0]}, Loss = {loss.item():.6f}\n")
  header = f"{'张量名称':<10} {'形状':<14} {'allclose':<10} {'max_abs_err':<14} {'rel_err':<14}"
  print(header)
  print("-" * len(header))

  # 先展示关键中间张量
  for name in ["logits", "h", "hpreact", "bnraw", "hprebn", "embcat", "emb"]:
    ref = cache[name].grad.detach()
    est = manual[name]
    max_abs = float((est - ref).abs().max().item())
    rel_err = max_abs / max(float(ref.abs().max().item()), 1e-12)
    ok = bool(torch.allclose(est, ref, atol=1e-9, rtol=1e-7))
    print(
      f"{name:<10} {str(tuple(est.shape)):<14} {str(ok):<10} "
      f"{max_abs:<14.3e} {rel_err:<14.3e}"
    )

  print("-" * len(header))
  # 再展示全部 7 个可训练参数
  for name, stats in report.items():
    shape_str = str(tuple(parameters[name].shape))
    print(
      f"{name:<10} {shape_str:<14} {str(stats['close']):<10} "
      f"{stats['max_abs_error']:<14.3e} {stats['relative_error']:<14.3e}"
    )

  all_ok = all(item["close"] for item in report.values())
  print("-" * len(header))
  print(f"全部 7 个参数梯度校验通过: {all_ok} (误差均为 float64 机器精度 ~1e-16)")


if __name__ == "__main__":
  run_demo()
