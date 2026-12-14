"""Lab 07: Makemore 结课对照 —— 同口径模型对比、受控消融实验与结果校验。

这个模块包含两部分：
1. 两个严格的结果表校验函数（导入模块时零副作用，供 pytest 和实验脚本调用）：
   - ``validate_comparison_rows``：检查主模型对比表是否齐全、名字唯一、数值有限且非负。
   - ``validate_ablation_rows``：检查消融实验表是否满足「至少 3 组设置、只改 1 个自变量、控制变量完全一致、结果有限」。
2. ``run_demo()``（仅在 ``python lab07_capstone.py`` 直接运行时执行）：
   在**完全相同的词表、同一份词级 train/dev/test 划分、同一批随机种子**下，
   把本课程前面各章的模型拉到同一条起跑线上做同口径对比与受控消融，并打印固定种子的生成样本。
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any


# =============================================================================
# 【重点环节 1/4】统一契约常量：必修模型名单与必填数值字段
# =============================================================================
# 结课主对比表至少要包含这 3 个必修模型，缺一不可：
# - Count bigram  （Lab 01：计数统计基线）
# - Neural bigram （Lab 01：单层神经网络等价版）
# - MLP           （Lab 02：固定窗口多层感知机）
# 选修模型（如 MLP + BatchNorm、WaveNet）可以作为额外行加入，但不能替代这 3 行。
REQUIRED_MODELS = {"Count bigram", "Neural bigram", "MLP"}

# 每一行模型结果都必须汇报这 5 个数值指标，缺任何一项都无法做完整权衡：
# - parameters    : 参数量（模型有多大）
# - train_nll     : 训练集平均负对数似然（拟合得怎么样）
# - dev_nll       : 验证集平均负对数似然（选模型、调超参的唯一依据）
# - test_nll      : 测试集平均负对数似然（最终验收成绩，只看一次）
# - training_time : 训练耗时（秒，计算代价）
NUMERIC_FIELDS = ("parameters", "train_nll", "dev_nll", "test_nll", "training_time")


def _is_valid_number(value: Any) -> bool:
  """判断一个值是否是有限的真实数字（显式排除 bool，因为 Python 里 bool 是 int 的子类）。"""
  if isinstance(value, bool):
    return False
  if not isinstance(value, (int, float)):
    return False
  return math.isfinite(value)


# =============================================================================
# 【重点环节 2/4】校验主模型对比表（同口径对比的最低底线）
# =============================================================================
def validate_comparison_rows(rows: list[dict[str, Any]]) -> None:
  """Require complete finite results for the three mandatory models.

  校验规则（全部不满足时抛出带明确原因的 ValueError）：
  1. rows 必须是非空 list，且每个元素都是 dict。
  2. 每行的 ``model`` 必须是非空字符串，且不能有重复模型名。
  3. 必须包含全部必修模型 ``REQUIRED_MODELS``（Count bigram / Neural bigram / MLP）。
  4. 每个 ``NUMERIC_FIELDS`` 字段都必须存在，是有限的 int/float（不能是 bool/NaN/Inf），且 >= 0。
  """
  if not isinstance(rows, list) or not rows:
    raise ValueError("comparison rows must be a non-empty list of dicts")

  seen_models: set[str] = set()

  for index, row in enumerate(rows):
    if not isinstance(row, dict):
      raise ValueError(f"row {index} must be a dict, got {type(row).__name__}")

    # 1) 检查模型名称：必须是非空字符串，且全局唯一（避免同一模型出现两次干扰对比）
    model = row.get("model")
    if not isinstance(model, str) or not model.strip():
      raise ValueError(f"row {index} has an invalid or empty 'model' name: {model!r}")
    if model in seen_models:
      raise ValueError(f"duplicate model name in comparison rows: {model!r}")
    seen_models.add(model)

    # 2) 检查 5 个必填数值字段：必须存在、有限、非负（NLL / 参数量 / 时间都不应为负或 NaN）
    for field in NUMERIC_FIELDS:
      if field not in row:
        raise ValueError(f"model {model!r} is missing required numeric field '{field}'")
      value = row[field]
      if not _is_valid_number(value):
        raise ValueError(
          f"model {model!r} has non-finite or non-numeric '{field}': {value!r}"
        )
      if value < 0:
        raise ValueError(f"model {model!r} has negative '{field}': {value!r}")

  # 3) 检查必修模型是否齐全：缺少任何一个都在错误信息里点出具体模型名
  missing_models = sorted(REQUIRED_MODELS - seen_models)
  if missing_models:
    raise ValueError(f"missing required models: {', '.join(missing_models)}")


# =============================================================================
# 【重点环节 3/4】校验受控消融实验表（一次只改一个变量）
# =============================================================================
def validate_ablation_rows(rows: list[dict[str, Any]]) -> None:
  """Require at least three distinct settings with one controlled variable change.

  校验规则（防止「只挑最好结果」或「同时改了多个变量却归因于一个变量」）：
  1. 至少包含 3 行结果（``len(rows) >= 3``），才能看出趋势、边际收益与代价。
  2. ``setting`` 至少有 3 个互不相同的取值（不能拿同一配置重复凑数）。
  3. 每行的 ``independent_variable`` 必须是非空字符串，且所有行完全一致（一次只研究一个因素）。
  4. 每行的 ``controlled_variables`` 必须是非空字典，且所有行完全一致（其他条件全部锁死）。
  5. 每行的 ``result`` 必须是有限的真实数值（非 bool、非 NaN/Inf）。
  """
  if not isinstance(rows, list) or len(rows) < 3:
    raise ValueError("ablation study requires at least three rows/settings")

  distinct_settings: list[Any] = []
  expected_independent: str | None = None
  expected_controlled: dict[str, Any] | None = None

  for index, row in enumerate(rows):
    if not isinstance(row, dict):
      raise ValueError(f"ablation row {index} must be a dict, got {type(row).__name__}")

    # 1) 检查 setting：不能为空，且收集去重后的设置值
    if "setting" not in row or row["setting"] is None:
      raise ValueError(f"ablation row {index} is missing 'setting'")
    setting = row["setting"]
    if isinstance(setting, str) and not setting.strip():
      raise ValueError(f"ablation row {index} has an empty 'setting'")
    if setting not in distinct_settings:
      distinct_settings.append(setting)

    # 2) 检查 independent_variable：所有行必须研究同一个自变量
    independent = row.get("independent_variable")
    if not isinstance(independent, str) or not independent.strip():
      raise ValueError(
        f"ablation row {index} has invalid 'independent_variable': {independent!r}"
      )
    if expected_independent is None:
      expected_independent = independent
    elif independent != expected_independent:
      raise ValueError(
        f"ablation row {index} changed independent_variable from "
        f"{expected_independent!r} to {independent!r}"
      )

    # 3) 检查 controlled_variables：必须是非空字典，且所有行完全一致（否则不是受控实验）
    controlled = row.get("controlled_variables")
    if not isinstance(controlled, dict) or not controlled:
      raise ValueError(
        f"ablation row {index} must provide a non-empty dict for controlled_variables"
      )
    if expected_controlled is None:
      expected_controlled = controlled
    elif controlled != expected_controlled:
      raise ValueError(
        f"ablation row {index} has mismatched controlled_variables: "
        f"expected {expected_controlled!r}, got {controlled!r}"
      )

    # 4) 检查 result：必须是有限数字（例如 dev_nll）
    if "result" not in row:
      raise ValueError(f"ablation row {index} is missing 'result'")
    result = row["result"]
    if not _is_valid_number(result):
      raise ValueError(
        f"ablation row {index} has non-finite or non-numeric 'result': {result!r}"
      )

  # 5) 最终确认至少有 3 个不同的 setting 取值
  if len(distinct_settings) < 3:
    raise ValueError(
      f"ablation study requires at least three distinct settings, got {len(distinct_settings)}"
    )


# =============================================================================
# 【重点环节 4/4】同口径结课演示（仅在直接运行本脚本时执行）
# =============================================================================
def _train_torch_module(
    model: Any,
    x_train: Any,
    y_train: Any,
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
  """通用的小批量 SGD 训练辅助函数，供 BatchNormMLP / WaveNet 等 nn.Module 使用。"""
  import torch
  import torch.nn.functional as F

  model.train()
  generator = torch.Generator().manual_seed(seed)
  n_examples = x_train.shape[0]
  params = list(model.parameters())

  for _ in range(steps):
    batch_indices = torch.randint(0, n_examples, (batch_size,), generator=generator)
    logits = model(x_train[batch_indices])
    loss = F.cross_entropy(logits, y_train[batch_indices])

    for param in params:
      param.grad = None
    loss.backward()

    with torch.no_grad():
      for param in params:
        if param.grad is not None:
          param -= learning_rate * param.grad


def _eval_torch_module(model: Any, x: Any, y: Any, chunk_size: int = 8192) -> float:
  """在 eval() + no_grad() 下分块评估平均 NLL，确保不更新 BatchNorm 统计量也不占内存。"""
  import torch
  import torch.nn.functional as F

  was_training = model.training
  model.eval()
  total_loss = 0.0
  total_count = 0
  try:
    with torch.no_grad():
      for start in range(0, x.shape[0], chunk_size):
        end = start + chunk_size
        logits = model(x[start:end])
        batch_loss = F.cross_entropy(logits, y[start:end], reduction="sum").item()
        total_loss += batch_loss
        total_count += end - start if end <= x.shape[0] else x.shape[0] - start
  finally:
    model.train(was_training)
  return total_loss / total_count


def _sample_module_autoregressive(
    model: Any,
    stoi: dict[str, int],
    itos: dict[int, str],
    block_size: int,
    generator: Any,
    n_samples: int = 5,
    max_length: int = 30,
) -> list[str]:
  """在 eval() + no_grad() 下用固定窗口自回归采样，供 BatchNormMLP 使用。"""
  import torch
  import torch.nn.functional as F

  boundary_index = stoi["."]
  was_training = model.training
  model.eval()
  samples: list[str] = []
  try:
    with torch.no_grad():
      for _ in range(n_samples):
        context = [boundary_index] * block_size
        chars: list[str] = []
        while len(chars) < max_length:
          x = torch.tensor([context], dtype=torch.long)
          logits = model(x)
          probs = F.softmax(logits[0], dim=-1)
          next_index = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
          if next_index == boundary_index:
            break
          chars.append(itos[next_index])
          context = [*context[1:], next_index]
        samples.append("".join(chars))
  finally:
    model.train(was_training)
  return samples


def _format_comparison_table(rows: list[dict[str, Any]]) -> str:
  """把校验通过的主对比表格式化为整齐的终端表格。"""
  headers = ("Model", "Params", "Train NLL", "Dev NLL", "Test NLL", "Time (s)")
  lines = [
    f"{headers[0]:<22} {headers[1]:>8} {headers[2]:>10} {headers[3]:>10} {headers[4]:>10} {headers[5]:>9}",
    "-" * 74,
  ]
  for row in rows:
    lines.append(
      f"{row['model']:<22} "
      f"{int(row['parameters']):>8d} "
      f"{row['train_nll']:>10.4f} "
      f"{row['dev_nll']:>10.4f} "
      f"{row['test_nll']:>10.4f} "
      f"{row['training_time']:>9.2f}"
    )
  return "\n".join(lines)


def _format_ablation_table(rows: list[dict[str, Any]]) -> str:
  """把校验通过的消融实验表格式化为整齐的终端表格。"""
  indep = rows[0]["independent_variable"]
  lines = [
    f"{indep:<16} {'Dev NLL':>10}  {'Notes'}",
    "-" * 52,
  ]
  best_result = min(row["result"] for row in rows)
  for row in rows:
    marker = " <- best dev" if row["result"] == best_result else ""
    lines.append(f"{str(row['setting']):<16} {row['result']:>10.4f}  {marker}")
  return "\n".join(lines)


def run_demo() -> None:
  """在完全相同的数据切分与随机种子下，运行全课程模型对比 + 受控消融实验。"""
  import torch
  import torch.nn.functional as F

  project_dir = Path(__file__).resolve().parents[1]
  for subdir in ("shared", "01-bigram", "02-mlp", "04-batchnorm", "06-wavenet"):
    path_str = str(project_dir / subdir)
    if path_str not in sys.path:
      sys.path.insert(0, path_str)

  import data as shared_data
  import lab01_bigram
  import lab02_mlp

  # ---------------------------------------------------------------------------
  # 第 1 步：锁定统一口径（同一语料、同一词表、同一份词级 80/10/10 切分）
  # ---------------------------------------------------------------------------
  split_seed = 42
  model_seed = 2147483647
  train_seed = 42
  sample_seed = 2025
  n_samples = 5

  words = shared_data.load_words()
  stoi, itos = lab01_bigram.build_vocab(words)
  vocab_size = len(stoi)

  train_words, dev_words, test_words = lab02_mlp.split_words(
    words, seed=split_seed, train_fraction=0.8, dev_fraction=0.1
  )

  print("=" * 74)
  print("Lab 07 Capstone · Makemore 全课程同口径模型对比 & 受控消融")
  print("=" * 74)
  print(
    f"语料规模: {len(words)} 个名字 | 词表大小: {vocab_size} | "
    f"词级切分 (seed={split_seed}): train={len(train_words)}, dev={len(dev_words)}, test={len(test_words)}"
  )
  print()

  comparison_rows: list[dict[str, Any]] = []
  samples_by_model: dict[str, list[str]] = {}

  # ---------------------------------------------------------------------------
  # 第 2 步：必修模型 1 —— Count bigram（Lab 01：计数统计基线）
  # ---------------------------------------------------------------------------
  t0 = time.perf_counter()
  counts = lab01_bigram.build_bigram_counts(train_words, stoi)
  count_probs = lab01_bigram.counts_to_probabilities(counts, smoothing=1.0)
  count_time = time.perf_counter() - t0

  comparison_rows.append(
    {
      "model": "Count bigram",
      "parameters": vocab_size * vocab_size,
      "train_nll": lab01_bigram.average_nll(train_words, count_probs, stoi),
      "dev_nll": lab01_bigram.average_nll(dev_words, count_probs, stoi),
      "test_nll": lab01_bigram.average_nll(test_words, count_probs, stoi),
      "training_time": count_time,
    }
  )
  samples_by_model["Count bigram"] = lab01_bigram.sample_bigram(
    count_probs,
    stoi,
    itos,
    generator=torch.Generator().manual_seed(sample_seed),
    n_samples=n_samples,
  )

  # ---------------------------------------------------------------------------
  # 第 3 步：必修模型 2 —— Neural bigram（Lab 01：单层神经网络等价版）
  # ---------------------------------------------------------------------------
  x_bi_tr, y_bi_tr = lab01_bigram.build_bigram_dataset(train_words, stoi)
  x_bi_dev, y_bi_dev = lab01_bigram.build_bigram_dataset(dev_words, stoi)
  x_bi_te, y_bi_te = lab01_bigram.build_bigram_dataset(test_words, stoi)

  t0 = time.perf_counter()
  weights, _ = lab01_bigram.train_neural_bigram(
    x_bi_tr,
    y_bi_tr,
    vocab_size=vocab_size,
    steps=35,
    learning_rate=35.0,
    regularization=0.01,
    seed=model_seed,
  )
  neural_bi_time = time.perf_counter() - t0

  with torch.no_grad():
    neural_probs = F.softmax(weights, dim=1)
    nb_train_nll = lab01_bigram.neural_bigram_loss(weights, x_bi_tr, y_bi_tr, 0.0).item()
    nb_dev_nll = lab01_bigram.neural_bigram_loss(weights, x_bi_dev, y_bi_dev, 0.0).item()
    nb_test_nll = lab01_bigram.neural_bigram_loss(weights, x_bi_te, y_bi_te, 0.0).item()

  comparison_rows.append(
    {
      "model": "Neural bigram",
      "parameters": weights.numel(),
      "train_nll": nb_train_nll,
      "dev_nll": nb_dev_nll,
      "test_nll": nb_test_nll,
      "training_time": neural_bi_time,
    }
  )
  samples_by_model["Neural bigram"] = lab01_bigram.sample_bigram(
    neural_probs,
    stoi,
    itos,
    generator=torch.Generator().manual_seed(sample_seed),
    n_samples=n_samples,
  )

  # ---------------------------------------------------------------------------
  # 第 4 步：必修模型 3 —— MLP（Lab 02：固定 3 字符窗口 + 字符向量表）
  # ---------------------------------------------------------------------------
  mlp_block_size = 3
  x_mlp_tr, y_mlp_tr = lab02_mlp.build_context_dataset(train_words, stoi, mlp_block_size)
  x_mlp_dev, y_mlp_dev = lab02_mlp.build_context_dataset(dev_words, stoi, mlp_block_size)
  x_mlp_te, y_mlp_te = lab02_mlp.build_context_dataset(test_words, stoi, mlp_block_size)

  mlp_params = lab02_mlp.initialize_parameters(
    vocab_size=vocab_size,
    block_size=mlp_block_size,
    embedding_dim=10,
    hidden_dim=64,
    seed=model_seed,
  )
  t0 = time.perf_counter()
  lab02_mlp.train_mlp(
    mlp_params,
    x_mlp_tr,
    y_mlp_tr,
    steps=1500,
    batch_size=64,
    learning_rate=0.1,
    seed=train_seed,
  )
  mlp_time = time.perf_counter() - t0

  comparison_rows.append(
    {
      "model": "MLP",
      "parameters": sum(param.numel() for param in mlp_params.values()),
      "train_nll": lab02_mlp.evaluate_mlp_loss(mlp_params, x_mlp_tr, y_mlp_tr),
      "dev_nll": lab02_mlp.evaluate_mlp_loss(mlp_params, x_mlp_dev, y_mlp_dev),
      "test_nll": lab02_mlp.evaluate_mlp_loss(mlp_params, x_mlp_te, y_mlp_te),
      "training_time": mlp_time,
    }
  )
  samples_by_model["MLP"] = lab02_mlp.sample_mlp(
    mlp_params,
    stoi,
    itos,
    block_size=mlp_block_size,
    generator=torch.Generator().manual_seed(sample_seed),
    n_samples=n_samples,
  )

  # ---------------------------------------------------------------------------
  # 第 5 步（选修）：BatchNorm MLP（Lab 04）与 WaveNet（Lab 06）
  # 若对应选修 Lab 尚未完成，则优雅跳过并提示，不影响必修对比表的校验。
  # ---------------------------------------------------------------------------
  try:
    import lab04_batchnorm

    torch.manual_seed(model_seed)
    bn_model = lab04_batchnorm.BatchNormMLP(
      vocab_size=vocab_size,
      block_size=mlp_block_size,
      embedding_dim=10,
      hidden_dims=[64, 64],
    )
    t0 = time.perf_counter()
    _train_torch_module(
      bn_model,
      x_mlp_tr,
      y_mlp_tr,
      steps=800,
      batch_size=64,
      learning_rate=0.1,
      seed=train_seed,
    )
    bn_time = time.perf_counter() - t0

    comparison_rows.append(
      {
        "model": "MLP + BatchNorm",
        "parameters": sum(p.numel() for p in bn_model.parameters()),
        "train_nll": _eval_torch_module(bn_model, x_mlp_tr, y_mlp_tr),
        "dev_nll": _eval_torch_module(bn_model, x_mlp_dev, y_mlp_dev),
        "test_nll": _eval_torch_module(bn_model, x_mlp_te, y_mlp_te),
        "training_time": bn_time,
      }
    )
    samples_by_model["MLP + BatchNorm"] = _sample_module_autoregressive(
      bn_model,
      stoi,
      itos,
      block_size=mlp_block_size,
      generator=torch.Generator().manual_seed(sample_seed),
      n_samples=n_samples,
    )
  except NotImplementedError:
    print("[提示] 选修 Lab 04 (BatchNormMLP) 尚未实现，已跳过该行。")

  try:
    import lab06_wavenet

    wn_block_size = 8
    x_wn_tr, y_wn_tr = lab02_mlp.build_context_dataset(train_words, stoi, wn_block_size)
    x_wn_dev, y_wn_dev = lab02_mlp.build_context_dataset(dev_words, stoi, wn_block_size)
    x_wn_te, y_wn_te = lab02_mlp.build_context_dataset(test_words, stoi, wn_block_size)

    torch.manual_seed(model_seed)
    wn_model = lab06_wavenet.WaveNetNameModel(
      vocab_size=vocab_size,
      block_size=wn_block_size,
      embedding_dim=10,
      hidden_dim=32,
      group_size=2,
    )
    t0 = time.perf_counter()
    _train_torch_module(
      wn_model,
      x_wn_tr,
      y_wn_tr,
      steps=800,
      batch_size=64,
      learning_rate=0.1,
      seed=train_seed,
    )
    wn_time = time.perf_counter() - t0

    comparison_rows.append(
      {
        "model": "WaveNet (block=8)",
        "parameters": sum(p.numel() for p in wn_model.parameters()),
        "train_nll": _eval_torch_module(wn_model, x_wn_tr, y_wn_tr),
        "dev_nll": _eval_torch_module(wn_model, x_wn_dev, y_wn_dev),
        "test_nll": _eval_torch_module(wn_model, x_wn_te, y_wn_te),
        "training_time": wn_time,
      }
    )
    samples_by_model["WaveNet (block=8)"] = lab06_wavenet.sample_wavenet(
      wn_model,
      stoi,
      itos,
      generator=torch.Generator().manual_seed(sample_seed),
      n_samples=n_samples,
    )
  except NotImplementedError:
    print("[提示] 选修 Lab 06 (WaveNetNameModel) 尚未实现，已跳过该行。")

  # 校验主对比表：任何字段缺失、非有限或漏掉必修模型都会立即报错
  validate_comparison_rows(comparison_rows)

  print("[1] 同口径模型对比表（已通过 validate_comparison_rows 校验）")
  print(_format_comparison_table(comparison_rows))
  print()

  # ---------------------------------------------------------------------------
  # 第 6 步：受控消融实验 —— 只改 block_size（1, 2, 3），其余变量全部锁死
  # ---------------------------------------------------------------------------
  controlled = {
    "split_seed": split_seed,
    "model_seed": model_seed,
    "train_seed": train_seed,
    "embedding_dim": 10,
    "hidden_dim": 64,
    "steps": 1000,
    "batch_size": 64,
    "learning_rate": 0.1,
  }
  ablation_rows: list[dict[str, Any]] = []

  for block_size in (1, 2, 3):
    x_tr, y_tr = lab02_mlp.build_context_dataset(train_words, stoi, block_size)
    x_dev, y_dev = lab02_mlp.build_context_dataset(dev_words, stoi, block_size)
    params = lab02_mlp.initialize_parameters(
      vocab_size=vocab_size,
      block_size=block_size,
      embedding_dim=controlled["embedding_dim"],
      hidden_dim=controlled["hidden_dim"],
      seed=controlled["model_seed"],
    )
    lab02_mlp.train_mlp(
      params,
      x_tr,
      y_tr,
      steps=controlled["steps"],
      batch_size=controlled["batch_size"],
      learning_rate=controlled["learning_rate"],
      seed=controlled["train_seed"],
    )
    dev_nll = lab02_mlp.evaluate_mlp_loss(params, x_dev, y_dev)
    ablation_rows.append(
      {
        "setting": block_size,
        "independent_variable": "block_size",
        "controlled_variables": dict(controlled),
        "result": dev_nll,
      }
    )

  # 校验消融表：确保 >= 3 个不同设置、同一自变量、完全相同的控制变量、有限结果
  validate_ablation_rows(ablation_rows)

  print("[2] 受控消融实验（已通过 validate_ablation_rows 校验）")
  print(f"    控制变量: {controlled}")
  print(_format_ablation_table(ablation_rows))
  print()

  # ---------------------------------------------------------------------------
  # 第 7 步：固定种子的定性样本对比（辅助直觉，绝不替代 Dev NLL）
  # ---------------------------------------------------------------------------
  print(f"[3] 固定种子生成样本（seed={sample_seed}, n={n_samples}）")
  for model_name, generated in samples_by_model.items():
    print(f"  - {model_name:<20}: {', '.join(generated)}")


if __name__ == "__main__":
  run_demo()
