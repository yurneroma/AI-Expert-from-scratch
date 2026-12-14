"""Health checks for course files, rendered slides, and runtime."""

import importlib
from pathlib import Path

import torch

from data import default_data_path, load_words


PROJECT_DIR = Path(__file__).resolve().parent
LABS = {
  "01-bigram": "lab01_bigram",
  "02-mlp": "lab02_mlp",
  "03-diagnostics": "lab03_diagnostics",
  "04-batchnorm": "lab04_batchnorm",
  "05-backprop": "lab05_backprop",
  "06-wavenet": "lab06_wavenet",
  "07-capstone": "lab07_capstone",
}


def test_required_course_material_exists():
  expected = [
    "README.md",
    "schedule.md",
    "scripts/render_slides.py",
  ]
  for lab, module in LABS.items():
    expected += [
      f"{lab}/README.md",
      f"{lab}/notes.md",
      f"{lab}/slides.md",
      f"{lab}/slides.html",
      f"{lab}/{module}.py",
      f"{lab}/check_{module}.py",
    ]
  missing = [path for path in expected if not (PROJECT_DIR / path).is_file()]
  assert not missing, f"missing course files: {missing}"


def test_student_modules_import_without_side_effects():
  for module in LABS.values():
    importlib.import_module(module)


def test_lab_files_have_no_unimplemented_todos():
  offenders = []
  for lab, module in LABS.items():
    path = PROJECT_DIR / lab / f"{module}.py"
    text = path.read_text(encoding="utf-8")
    if 'NotImplementedError("TODO' in text:
      offenders.append(f"{lab}/{module}.py")
  assert not offenders, f"unimplemented TODO stubs found in: {offenders}"


def test_bundled_dataset_is_available_offline():
  words = load_words(PROJECT_DIR / "data" / "names_small.txt")
  assert default_data_path().is_file()
  assert len(words) >= 50
  assert all(word.isalpha() and word.islower() for word in words)


def test_runtime_has_required_pytorch_features():
  generator = torch.Generator().manual_seed(42)
  values = torch.randn(4, generator=generator)
  assert values.shape == (4,)
  assert torch.isfinite(values).all()


def test_student_files_exist_and_are_nonempty():
  student_files = [PROJECT_DIR / lab / f"{module}.py" for lab, module in LABS.items()]
  assert len(student_files) == len(LABS)
  assert all(path.stat().st_size > 500 for path in student_files)
