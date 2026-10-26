# -*- coding: utf-8 -*-
"""recsys/model.py — implicit ALS на CPU.

Почему implicit ALS:
  * CPU-only, без GPU/облака — ровно наш ноутбук;
  * работает с разреженной user×item матрицей (CSR) и никогда её не плотнит;
  * на MovieLens-1M (~568k train-позитивов) обучение занимает секунды.

Обратная связь — implicit: в матрицу попадают только позитивы (rating >= 4),
а «сила» позитива задаётся режимом confidence:
  * "binary"       — все позитивы равны 1.0 (чистый implicit-фидбек);
  * "rating"       — 1 + alpha * (rating - 3), т.е. пятёрка весит больше четвёрки.
Выбор режима и alpha фиксируется в REPORT.md и в meta.json артефакта.

Модуль только обучает. Ранжирование, cold-start и сериализация — recsys/recommend.py.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix

from recsys.data import Dataset

try:  # pragma: no cover - импорт нужен только на этапе обучения
    from implicit.als import AlternatingLeastSquares
except Exception:  # pragma: no cover
    AlternatingLeastSquares = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ALSConfig:
    factors: int = 64
    regularization: float = 0.05
    iterations: int = 20
    alpha: float = 40.0
    confidence: str = "binary"  # "binary" | "rating"
    seed: int = 42

    @classmethod
    def from_env(cls) -> "ALSConfig":
        """Дефолты — продакшн-конфиг; env-переменные нужны только для тюнинга."""
        return cls(
            factors=int(os.getenv("RECSYS_FACTORS") or cls.factors),
            regularization=float(os.getenv("RECSYS_REG") or cls.regularization),
            iterations=int(os.getenv("RECSYS_ITER") or cls.iterations),
            alpha=float(os.getenv("RECSYS_ALPHA") or cls.alpha),
            confidence=os.getenv("RECSYS_CONFIDENCE") or cls.confidence,
            seed=int(os.getenv("RECSYS_SEED") or cls.seed),
        )


@dataclass
class TrainedModel:
    user_factors: np.ndarray
    item_factors: np.ndarray
    config: ALSConfig
    train_seconds: float
    confidence_nnz: int

    def summary(self) -> dict:
        return {
            "als": asdict(self.config),
            "als_train_seconds": round(self.train_seconds, 3),
            "als_confidence_nnz": self.confidence_nnz,
            "factors_bytes": int(self.user_factors.nbytes + self.item_factors.nbytes),
        }


def confidence_matrix(ds: Dataset, cfg: ALSConfig) -> csr_matrix:
    """CSR user×item, значения — уверенность в позитиве. Плотной копии не существует."""
    user, item, _ = ds.train_coo()
    if cfg.confidence == "binary":
        values = np.ones(len(user), dtype=np.float32)
    elif cfg.confidence == "rating":
        # ds.train_rating выровнен с train_coo(): 4 -> 1+alpha, 5 -> 1+2*alpha
        values = 1.0 + cfg.alpha * (ds.train_rating - 3.0)
    else:
        raise ValueError(f"unknown confidence mode: {cfg.confidence}")
    values = np.maximum(values, 1e-4).astype(np.float32)
    matrix = csr_matrix((values, (user, item)), shape=ds.train.shape, dtype=np.float32)
    matrix.sort_indices()
    return matrix


def train(
    ds: Dataset,
    cfg: Optional[ALSConfig] = None,
    verbose: bool = True,
) -> TrainedModel:
    if AlternatingLeastSquares is None:
        raise SystemExit(
            "implicit не установлен: `pip install -r requirements-train.txt` "
            "(serving-контейнеру implicit не нужен, там готовые факторы в model.pkl)"
        )
    cfg = cfg or ALSConfig.from_env()
    conf = confidence_matrix(ds, cfg)
    if verbose:
        print(
            f"[als] factors={cfg.factors} reg={cfg.regularization} iter={cfg.iterations} "
            f"alpha={cfg.alpha} confidence={cfg.confidence} nnz={conf.nnz}"
        )
    model = AlternatingLeastSquares(
        factors=cfg.factors,
        regularization=cfg.regularization,
        iterations=cfg.iterations,
        random_state=cfg.seed,
        use_gpu=False,
    )
    # implicit не любит, когда BLAS сам себе устраивает threadpool: явно
    # ограничиваем его одним потоком (иначе OpenBLAS-варнинг и просадка скорости).
    threadpool = None
    try:  # threadpoolctl ставится вместе с implicit
        from threadpoolctl import threadpool_limits

        threadpool = threadpool_limits(limits=1, user_api="blas")
    except Exception:
        threadpool = None
    try:
        t0 = time.perf_counter()
        model.fit(conf, show_progress=False)
        seconds = time.perf_counter() - t0
    finally:
        if threadpool is not None:
            threadpool.unregister()
    if verbose:
        print(f"[als] обучено за {seconds:.2f} c")

    return TrainedModel(
        user_factors=np.asarray(model.user_factors, dtype=np.float32),
        item_factors=np.asarray(model.item_factors, dtype=np.float32),
        config=cfg,
        train_seconds=seconds,
        confidence_nnz=int(conf.nnz),
    )
