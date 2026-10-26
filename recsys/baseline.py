# -*- coding: utf-8 -*-
"""recsys/baseline.py — most-popular бейзлайн («Most Popular This Week»).

Это тот самый rail, который продукт выдаёт за персонализацию: один и тот же
топ-10 всем пользователям. Popularity считается СТРОГО по train-матрице
(recsys/split.check_popularity_train_only это проверяет).

Порядок детерминированный: сортировка по (-count, item index), поэтому
одинаковые счётчики не «прыгают» между запусками.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix


def popularity_counts(train: csr_matrix) -> np.ndarray:
    """Количество train-взаимодействий на айтем. Вход — только train-матрица."""
    counts = np.asarray(train.sum(axis=0), dtype=np.float64).ravel()
    return np.rint(counts).astype(np.int64)


def ranked_items(counts: np.ndarray) -> np.ndarray:
    """Индексы айтемов по убыванию популярности, тай-брейк по item index."""
    counts = np.asarray(counts)
    return np.lexsort((np.arange(len(counts)), -counts)).astype(np.int32)


@dataclass
class PopularityBaseline:
    counts: np.ndarray
    order: np.ndarray

    @classmethod
    def fit(cls, train: csr_matrix) -> "PopularityBaseline":
        counts = popularity_counts(train)
        return cls(counts=counts, order=ranked_items(counts))

    def top(self, n: int = 10, exclude: Optional[np.ndarray] = None) -> np.ndarray:
        """Топ-n айтемов. `exclude` — необязательный набор индексов, которые нельзя показывать."""
        if exclude is None or len(exclude) == 0:
            return self.order[:n]
        banned = np.zeros(len(self.order), dtype=bool)
        banned[np.asarray(exclude, dtype=np.int64)] = True
        return self.order[~banned[self.order]][:n]

    def recommend_for(self, user_idx: np.ndarray, n: int = 10) -> np.ndarray:
        """Одинаковый топ-n на каждого пользователя (поведение «популярной полки»)."""
        top = self.top(n)
        return np.tile(top, (len(user_idx), 1))

    def score_items(self, item_idx: np.ndarray) -> np.ndarray:
        return self.counts[np.asarray(item_idx, dtype=np.int64)].astype(np.float64)
