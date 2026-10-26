# -*- coding: utf-8 -*-
"""recsys/clean.py — удаление сгенерированных артефактов (`make clean`).

Сознательно НЕ трогает:
  * data/  — скачанный MovieLens-1M (make data снова его не качает);
  * models/recommender/1.0.0/{model.pkl,meta.json} — это закоммиченный артефакт,
    без него `make run` поднял бы сервис без модели.

Удаляет только то, что пересобирается командами: метрики, бенч-CSV, кэши.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
GENERATED_FILES = (
    ROOT / "metrics" / "recsys_metrics.json",
    ROOT / "metrics" / "bench_recommend.csv",
    ROOT / "metrics" / "benchmark.csv",
)
CACHE_DIRS = (".pytest_cache", ".ruff_cache", ".mypy_cache", "__pycache__")


def _remove_caches() -> List[Path]:
    removed: List[Path] = []
    for pattern in CACHE_DIRS:
        for path in ROOT.rglob(pattern):
            if path.is_dir() and ".venv" not in path.parts:
                shutil.rmtree(path, ignore_errors=True)
                removed.append(path)
    return removed


def main() -> int:
    removed: List[Path] = []
    for path in GENERATED_FILES:
        if path.exists():
            path.unlink()
            removed.append(path)
    removed.extend(_remove_caches())

    print("[clean] удалено:")
    for path in removed:
        print(f"  - {path.relative_to(ROOT)}")
    if not removed:
        print("  (нечего удалять)")
    print("[clean] сохранены: data/, models/recommender/1.0.0/{model.pkl,meta.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
