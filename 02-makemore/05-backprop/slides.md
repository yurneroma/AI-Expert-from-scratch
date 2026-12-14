---
title: "手写反向传播：把 Autograd 拆成透明零件"
subtitle: "不调 loss.backward()，沿着计算图倒推每一个梯度"
course: "02 · Makemore 从零构建语言模型"
lecture: "Lecture 05"
lang: zh-CN
---

# 今天要解决的核心问题

在前四讲里，只要写下一行 `loss.backward()`，PyTorch 就会像魔法一样帮我们算出所有参数的梯度。

这节课我们要把这层“魔法黑盒”彻底撬开：

> **完全不调用 `loss.backward()`，纯手工沿着计算图一步步倒推，能不能算出和 PyTorch 一模一样（精确到 10⁻¹⁶）的梯度？**

今天分四幕走完：
1. **建立直觉**：为什么不能只靠黑盒 Autograd？掌握万能的「黄金形状法则」。
2. **输出层倒推**：CrossEntropy + Softmax、线性层、Tanh 逐个击破。
3. **闯过深水区**：拆解 BatchNorm 的双分支汇聚，以及 Embedding 的重复索引累加。
4. **双精度验收**：用 `float64` 与 PyTorch Autograd 逐项对齐到机器精度。

---

# 为什么不能只靠 Autograd？

Andrej Karpathy 有一句名言：**「反向传播是一个漏水的抽象（Leaky Abstraction）。」**

平时顺风顺水时，把 `loss.backward()` 当黑盒完全没问题；可一旦训练出故障，黑盒就会漏水：

- **Loss 突然变成 `NaN`**：是 `log(0)`、方差开方除以零，还是某一步梯度直接炸飞了？
- **某一层死活学不动**：是不是 `tanh` 饱和后局部导数趋近于 `0`，把上游梯度彻底掐断了？
- **手改网络或自定义算子**：代码没报错、形状也对得上，但梯度悄悄少算了一条支路，模型怎么调都不收敛。

```text
只会调 loss.backward()  ──►  出了 bug 只能盲目换学习率、换种子
看懂每一步梯度怎么流    ──►  一眼定位“哪一层把梯度弄没了 / 弄炸了”
```

> **本课目标不是取代 PyTorch，而是亲眼看清 Autograd 在幕后到底做了哪些记账工作。**

---

# 全景图：今天要拆解的计算图

我们要对一个完整的微型网络（`B` 批大小、`T` 上下文长、`E` 词向量维、`H` 隐藏宽、`V` 词表大小）做全图手写反向传播：

```text
inputs (B, T)
  │
  ▼  查表 C[inputs]
emb (B, T, E) ──► reshape ──► embcat (B, T*E)
                                  │
                                  ▼  @ W1 + b1
                              hprebn (B, H)
                                  │
                                  ▼  BatchNorm（故意拆成 7 个基础步骤）
                              hpreact (B, H)
                                  │
                                  ▼  tanh
                                 h (B, H)
                                  │
                                  ▼  @ W2 + b2
                              logits (B, V)
                                  │
                                  ▼  log_softmax + NLL mean
                                loss ()   ◀── 反向传播从这里出发！
```

一共 **7 个可训练参数**：`C (V, E)`、`W1 (T*E, H)`、`b1 (H,)`、`bngain (1, H)`、`bnbias (1, H)`、`W2 (H, V)`、`b2 (V,)`。

---

# 黄金形状法则：最强的防错铁律

在动手推第一条公式之前，先刻在脑子里一条永远成立的铁律：

> **对于任意张量 `X`，它的梯度 `dX`（即 `∂loss / ∂X`）必须与 `X` 拥有完全相同的形状！**

原因极其朴素：`dX` 的每一个格子，都在回答同一个问题——**“如果 `X` 对应位置的数字增加一点点 `ε`，最终的标量 `loss` 会变化多少？”** 一一对应，形状自然丝毫不差。

由这条铁律，立刻推出反向传播里最常用的 **广播与求和对偶律**：

```text
前向传播（Forward）：把小形状复制/广播成大形状    (1, H) ──broadcast──► (B, H)
反向传播（Backward）：把大形状沿广播轴求和收回去   (B, H) ──sum(dim=0)──► (1, H)
```

- **生活直觉**：前向时一个偏置 `b[j]` 被批量里全部 `B` 个样本共用；反向时，这 `B` 个样本对 `b[j]` 提出的修改意见必须**全部加起来**，才是 `b[j]` 收到的总梯度。

---

# 反向第 1 站（上）：改一下 `logits`，`loss` 怎么变？

先别急着背公式，拿一个具体的小例子感受一下！

假设 `B = 1`，词表只有 3 个字符，模型算出的预测概率是 `p = [0.20, 0.70, 0.10]`，而正确答案是 **索引 1**。

现在分别轻轻往上拨动某一个 `logit` 一点点，看看 `loss = -ln(p₁)` 会怎么动：

- **拨高错误选项 `logit₀`（概率 `0.20`）**：
  - Softmax 分母 `∑ exp(logits)` 变大，把正确答案的概率 `p₁` 挤小了，`loss` 随之**变大**！
  - 而且这个错误选项原本占比越大（`0.20` vs `0.10`），挤占效应越强——梯度恰好是 **`+0.20`** 和 **`+0.10`**。
- **拨高正确选项 `logit₁`（概率 `0.70`）**：
  - 分子直接变大让 `loss` 猛降（贡献 **`-1.00`**）；但分母也跟着略微变大产生一点反作用（贡献 **`+0.70`**）。
  - 两股力量抵消后，净梯度正好是 **`0.70 - 1.00 = -0.30`**！

> 你看，完全不用死记硬背，SoftMax 里的“分母竞争效应”已经把梯度公式明明白白讲出来了！

---

# 反向第 1 站（下）：CrossEntropy + Softmax 的 3 行公式

把刚才的直觉写成公式，并补上批量平均的 `1 / B`：

```text
∂loss / ∂logits[i, k]  =  ( p[i, k] - 1[k == y_i] ) / B
```

再回头看刚才 `B = 1` 的 3 分类例子，感受一下它的对称之美：

| 字符索引 | 预测概率 `p` | 真实标签 `one_hot` | 梯度 `dlogits = p - one_hot` | 梯度下降时的效果 |
| :---: | :---: | :---: | :---: | :--- |
| `0`（错） | `0.20` | `0` | `+0.20` | 减去正梯度 → **压低打分** |
| **`1`（对）** | **`0.70`** | **`1`** | **`-0.30`** | 减去负梯度 → **抬高打分** |
| `2`（错） | `0.10` | `0` | `+0.10` | 减去正梯度 → **压低打分** |

- 每一行梯度之和精确等于 `0`（`+0.20 - 0.30 + 0.10 = 0`）：**抬高正确答案的力，刚好等于压低所有错误答案的合力！**
- 翻译成 PyTorch 代码只需要 3 行：

```python
dlogits = torch.softmax(logits, dim=1)
dlogits[torch.arange(batch_size), targets] -= 1.0
dlogits /= batch_size
```

---

# 反向第 2 站：线性层——用形状拼积木，不用死背公式

拿到 `dlogits (B, V)` 后，往回退一步就是输出线性层：`logits = h @ W2 + b2`。

先回忆最简单的标量情形 `y = x × w + b`：
- `dx = dy × w`，`dw = x × dy`，`db = dy`。

到了矩阵情形，**千万不要死背谁在前、谁转置**——直接拿「黄金形状法则」拼积木，只有唯一一种合法拼法：

| 要算谁？ | 目标形状 | 手里有的材料 | 唯一能拼出目标形状的写法 |
| :---: | :---: | :--- | :--- |
| `dh` | `(B, H)` | `dlogits (B, V)`、`W2 (H, V)` | `dlogits @ W2.T` → `(B, V) @ (V, H)` |
| `dW2` | `(H, V)` | `h (B, H)`、`dlogits (B, V)` | `h.T @ dlogits` → `(H, B) @ (B, V)` |
| `db2` | `(V,)` | `dlogits (B, V)` | `dlogits.sum(dim=0)` → 沿 `B` 维求和 |

```python
dh  = dlogits @ W2.T       # (B, H)
dW2 = h.T @ dlogits        # (H, V)
db2 = dlogits.sum(dim=0)   # (V,)
```

> 只要记住标量乘法规律 + 目标形状对齐，任何线性层的反向 3 秒就能写对！

---

# 反向第 3 站：激活函数 `tanh`——死神经元的数学真相

再往回退一步是 `h = torch.tanh(hpreact)`。

`tanh` 是**逐元素（elementwise）**操作：第 `(i, j)` 个输出只受第 `(i, j)` 个输入影响。由微积分可知：

```text
d(tanh(x)) / dx  =  1 - tanh(x)²  =  1 - h²
```

乘上上游传来的梯度 `dh`，只要一行代码：

```python
dhpreact = (1.0 - h**2) * dh   # (B, H)
```

还记得 Lecture 03 里看到的 **“死神经元（Dead Neuron）”** 吗？这行代码就是根本原因：

| 激活前 `hpreact` | 激活后 `h = tanh(hpreact)` | 局部导数 `1 - h²` | 上游梯度 `dh` 的命运 |
| :---: | :---: | :---: | :--- |
| `0.0` | `0.000` | **`1.000`** | 原封不动通过 |
| `1.0` | `0.762` | `0.420` | 衰减一半 |
| `3.0` | `0.995` | `0.010` | 几乎被捏扁 |
| **`5.0`** | **`0.9999`** | **`0.0002`** | **直接归零，梯度彻底断流！** |

---

# 反向第 4 站（序）：BatchNorm 仿射层与 `keepdim=True`

穿过 `tanh` 后，我们进入 BatchNorm 的最后一步——可学习的缩放与平移：

```python
hpreact = bngain * bnraw + bnbias
# 形状: (B, H) = (1, H) * (B, H) + (1, H)
```

这里的 `bngain` 和 `bnbias` 形状都是 `(1, H)`，在前向时沿着 batch 维（`dim=0`）广播成了 `(B, H)`。

套用「广播与求和对偶律」，立刻写出三个梯度：

```python
dbngain = (bnraw * dhpreact).sum(dim=0, keepdim=True)   # (1, H)
dbnbias = dhpreact.sum(dim=0, keepdim=True)             # (1, H)
dbnraw  = bngain * dhpreact                             # (B, H)
```

- **为什么一定要写 `keepdim=True`？**
  - 不写 `keepdim=True`，`dbngain` 会变成 1D 形状 `(H,)`，违背「黄金形状法则」；
  - 保持 `(1, H)`，既与 `bngain` 严格同形，又能安全参与后续任何广播运算。

---

# 反向第 4 站（上）：BatchNorm 的双分支汇聚直觉

接下来是整堂课最精彩的一关。先做一个 1 秒钟的中学热身题：

> 已知 `y = x + x²`，求 `dy / dx`？
> 答：`x` 走了两条路（一条直接加进 `y`，一条先平方再加进 `y`），所以 **`dy / dx = 1 + 2x`**——**前向分叉，反向相加！**

现在把 BatchNorm 的归一化前向图画出来，你会一眼看到**两个分叉点（Fan-out）**：

```text
               ┌────────────────────(路径 1: 直接减)────────────────────┐
               │                                                        ▼
hprebn (B, H) ─┼─► bnmean = mean(hprebn) ─► (-1) ─► bndiff (B, H) ─(路径 A: 直接乘)─► bnraw (B, H)
               │                                       │                               ▲
               │                                       └─(路径 B: 平方→方差→开方倒数)──┘
               │                                           bndiff² → bnvar → bnvar_inv
```

- **分叉点 ① `bndiff`**：一边直接乘进 `bnraw`（路径 A），一边绕道方差 `bnvar` 再乘进 `bnraw`（路径 B）；
- **分叉点 ② `hprebn`**：一边直接减进 `bndiff`（路径 1），一边绕道均值 `bnmean` 再减进 `bndiff`（路径 2）。

> 牢记热身题的结论：**反向回到每一个分叉点时，必须把两条支路传回的梯度相加！**

---

# 反向第 4 站（中）：倒推前半段——从 `bnraw` 汇聚到 `dbndiff`

先沿 `bnraw = bndiff * bnvar_inv` 往回走，拆开路径 A 和路径 B：

**① 路径 A（直接乘）与分母倒数分支入口**：
```python
dbndiff_path_a = bnvar_inv * dbnraw                          # (B, H)
dbnvar_inv     = (bndiff * dbnraw).sum(dim=0, keepdim=True)  # (1, H) 广播求和
```

**② 沿路径 B 一步步倒推回 `bndiff`**：
- `bnvar_inv = (bnvar + eps) ** -0.5` → 幂函数求导 `(x^-0.5)' = -0.5 · x^-1.5`；
- `bnvar = bndiff2.mean(dim=0, keepdim=True)` → **均值反向**：每个样本贡献 `1/B`，上游梯度就均分 `1/B` 给每个样本；
- `bndiff2 = bndiff ** 2` → 平方求导为 `2 * bndiff`。

```python
dbnvar         = (-0.5 * (bnvar + eps) ** -1.5) * dbnvar_inv        # (1, H)
dbndiff2       = (1.0 / batch_size) * torch.ones_like(bndiff2) * dbnvar  # (B, H)
dbndiff_path_b = (2.0 * bndiff) * dbndiff2                          # (B, H)
```

**③ 两条支路在 `bndiff` 汇聚相加**：
```python
dbndiff = dbndiff_path_a + dbndiff_path_b                    # (B, H)
```

---

# 反向第 4 站（下）：倒推后半段——从 `bndiff` 汇聚到 `dhprebn`

拿到 `dbndiff (B, H)` 后，继续往回穿过 `bndiff = hprebn - bnmean` 和 `bnmean = hprebn.mean(dim=0, keepdim=True)`：

```python
# 路径 1：hprebn 直接作为被减数进入 bndiff
dhprebn_path_a = dbndiff                                              # (B, H)

# 路径 2：hprebn 先求均值 bnmean，再带负号减去
dbnmean        = (-dbndiff).sum(dim=0, keepdim=True)                  # (1, H)
dhprebn_path_b = (1.0 / batch_size) * torch.ones_like(hprebn) * dbnmean

# 两条支路在 hprebn 汇聚相加！
dhprebn = dhprebn_path_a + dhprebn_path_b                             # (B, H)
```

**常见大坑：总体方差 `1/B` vs 无偏方差 `1/(B-1)`**
- `forward_loss` 里算方差用的是 `bndiff2.mean(dim=0)`（分母为 `B`），所以反向必须是 `1.0 / batch_size`；
- 如果前向用 `B - 1`（Bessel 修正），反向却写了 `1.0 / B`，手写梯度和 Autograd 的误差会立刻从 `10⁻¹⁷` 暴涨到 **`10⁻²`**！

---

# 反向第 5 站：隐藏层 Linear、Reshape 与一个绝妙彩蛋

穿过 BatchNorm 拿到 `dhprebn (B, H)`，接下来两步瞬间畅通：

```python
# 1) 隐藏层线性变换 hprebn = embcat @ W1 + b1（套用第 2 站的形状拼图）
dembcat = dhprebn @ W1.T              # (B, T*E)
dW1     = embcat.T @ dhprebn          # (T*E, H)
db1     = dhprebn.sum(dim=0)          # (H,)

# 2) Reshape 反向：前向把 (B, T, E) 拍平成 (B, T*E)，反向原样捏回 (B, T, E)
demb    = dembcat.reshape(emb.shape)  # (B, T, E)
```

### 彩蛋：运行 Demo 时，你会发现 `db1` 几乎精确等于 `0`（约 `10⁻¹⁸`）！

这不是 bug，而是数学的必然：
- `hprebn = embcat @ W1 + b1` 紧接着就做了去均值 `hprebn - mean(hprebn)`；
- 无论你把 `b1` 调大多少，均值也会跟着增大一模一样的数，相减之后**完全抵消**；
- 数学上 `∂loss / ∂b1 ≡ 0`——这就是 Lecture 04 和 Lecture 06 里，**BatchNorm 前面的 `nn.Linear` 都要设 `bias=False`** 的铁证！

---

# 反向第 6 站（上）：Embedding 查表的重复索引陷阱

最后一站：把 `demb (B, T, E)` 送回词向量表 `C (V, E)`。

假设一个极小的 batch：`inputs = [[0, 1], [0, 2]]`。仔细看——**字符 `0` 在同一个 batch 里出现了 2 次！**

```text
inputs:   [ 0 , 1 ]          [ 0 , 2 ]
            │   │              │   │
            ▼   ▼              ▼   ▼
dC[0] ◀──── + ──────────────── +         ◀── 同一个词向量被查了 2 次！
dC[1] ◀──────── +
dC[2] ◀─────────────────────────── +
```

**新手最容易写出的致命 Bug**：

```python
# ❌ 严重错误！当 inputs 里有重复索引时，后面的写入会直接把前面的梯度覆盖掉！
dC = torch.zeros_like(C)
dC[inputs] = demb
```

想一想刚才的“分叉法则”：`C[0]` 在前向被读取了两次，相当于分叉出了两条路径通向 `loss`——**它的梯度必须相加，绝不能覆盖！**

---

# 反向第 6 站（下）：用 `index_add_` 安全累加词向量梯度

怎样用纯张量操作（不写慢吞吞的双重 Python `for` 循环）把重复索引的梯度安全累加起来？

PyTorch 提供了专门的累加算子 **`index_add_`**（把索引拍平为一维，把对应的梯度行逐个加进 `dC`）：

```python
dC = torch.zeros_like(C)                                            # (V, E)
dC.index_add_(0, inputs.reshape(-1), demb.reshape(-1, C.shape[1]))
```

拆解它的 3 个参数，一目了然：
- `0`：沿着 `dC` 的第 `0` 维（词表行号）累加；
- `inputs.reshape(-1)`：把 `(B, T)` 展平成 `(B*T,)` 的门牌号列表；
- `demb.reshape(-1, C.shape[1])`：把 `(B, T, E)` 展平成 `(B*T, E)`，与门牌号一一对应。

> 如果 token `0` 出现 5 次，它对应的 5 行梯度会被原原本本**全部加进 `dC[0]`**；没出现的字符行则保持 `0`。

---

# 终极验收：为什么核对梯度必须用 `float64`？

平时训练模型都用 `float32`，为什么 `lab05_backprop.py` 初始化参数时专门用了 **`dtype = torch.float64`**？

- `float32` 只有约 7 位有效数字，浮点加减顺序不同就会产生 `~10⁻⁶` 级别的舍入误差，容易把 `1/B` 写错、`eps` 漏掉这类小 bug 掩盖过去；
- `float64` 有约 **16 位有效数字**——只要你的推导完全正确，手写梯度与 PyTorch Autograd 的最大绝对误差会直接掉到 **`~10⁻¹⁷` ~ `10⁻¹⁸`**！

以下是运行 `lab05_backprop.py` 的真实对齐结果（`B=32, T=3, E=10, H=64, V=27`）：

| 张量名称 | 形状 | `allclose` | 最大绝对误差 `max_abs_err` |
| :--- | :---: | :---: | :---: |
| `logits` / `h` | `(32, 27)` / `(32, 64)` | `True` | `3.469e-18` / `2.168e-18` |
| `hpreact` / `hprebn` | `(32, 64)` / `(32, 64)` | `True` | `1.735e-18` / `1.301e-18` |
| `C` / `W1` | `(27, 10)` / `(30, 64)` | `True` | `6.072e-18` / `7.806e-18` |
| `bngain` / `bnbias` | `(1, 64)` / `(1, 64)` | `True` | `3.469e-18` / `5.204e-18` |
| `W2` / `b2` | `(64, 27)` / `(27,)` | `True` | `1.388e-17` / `6.939e-18` |

---

# 工程避坑：手写反向传播最容易踩的 3 个坑

概念全部打通后，把实现 `manual_backward` 时最容易翻车的 3 个细节单拎出来避雷：

**坑 1：忘了包 `with torch.no_grad():`**
- 反向传播代码里会用到 `W2`、`bngain` 这些开启了 `requires_grad=True` 的参数；不套 `torch.no_grad()`，PyTorch 会悄悄给你的反向计算再建一张二阶计算图，白占内存且返回的梯度不是 detached 状态。

**坑 2：对 `(1, H)` 参数求和时漏写 `keepdim=True`**
- `dbngain = (bnraw * dhpreact).sum(dim=0)` 会得到 `(H,)` 而非 `(1, H)`，和 `bngain` 形状不符，后续校验或广播直接翻车。

**坑 3：用 `dC[inputs] = demb` 代替 `index_add_`**
- 只要同一个 batch 里有任何重复字符（在 27 字母的词表里几乎 100% 发生），覆盖赋值就会静默丢梯度。

---

# 本课核心收获、下课预告与 Lab 05 导览

**本课 4 条带走的核心直觉**：
1. **黄金形状法则**：`dX.shape == X.shape` 是最强自检工具，线性层转置和广播求和全靠它秒推。
2. **三条万能记账律**：**前向广播 → 反向 `sum(..., keepdim=True)`**；**前向分叉 → 反向 `+` 汇聚**；**前向查表 → 反向 `index_add_` 累加**。
3. **CE + Softmax 合并梯度 `(p - one_hot) / B`**：压低错的、抬高对的，每行合力精确归零。
4. **用 `float64` 验收梯度**：真正正确的手写反向应该和 Autograd 对齐到 `~10⁻¹⁷`，而非勉强糊弄过 `10⁻³`。

> **下课预告（Lecture 06 · WaveNet 层次化上下文模型）**：
> 现在我们已经彻底掌握了深度 MLP 的训练、归一化与反向传播。下一课，我们把上下文窗口从 3 个字符拉长到 **8 个字符**，不再一股脑拍扁塞进一层，而是像折二叉树一样逐层融合相邻字符（`8 → 4 → 2 → 1`），用 **层次化感受野** 升级语言模型！

```bash
# 一键运行教学演示（打印 7 个中间张量 + 7 个参数的 float64 精度对照表）
uv run python 02-makemore/05-backprop/lab05_backprop.py

# 运行全部单元测试验证手写反向与对比报告
uv run pytest -q 02-makemore/05-backprop/check_lab05_backprop.py
```

打开 [lab05_backprop.py](lab05_backprop.py)，顺着代码里的 **5 个 `【重点环节】`** 对照本讲精读即可。
