# -*- coding: utf-8 -*-
"""recsys/split.py — temporal leave-last-ONE-out и проверки утечки.

Правило сплита: для каждого пользователя сортируем его взаимодействия по
timestamp (тай-брейк по item id, чтобы результат не зависел от порядка строк
в исходном файле) и последнее отдаём в test, всё остальное — в train.

Ровно один held-out item на пользователя => Recall@10 == HitRate@10.

Модуль нарочно содержит два «нечестных» сплита (random_leave_one_out,
random_fraction_split): они нужны, чтобы доказать, что проверки утечки умеют
падать. Никакой продакшн-код их не вызывает.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class LeaveOneOut:
    """Результат split'а на «сырых» (ещё не отфильтрованных) индексах."""

    train_user: np.ndarray  # int32, внутренние индексы пользователей
    train_item: np.ndarray  # int32
    train_ts: np.ndarray  # int64
    train_rating: np.ndarray  # float32
    test_user: np.ndarray  # int32, по одному элементу на пользователя
    test_item: np.ndarray  # int32
    test_ts: np.ndarray  # int64
    test_rating: np.ndarray  # float32
    n_users: int
    n_items: int
    is_temporal: bool = True

    def __len__(self) -> int:
        return int(len(self.test_user))


def temporal_leave_one_out(
    user: np.ndarray,
    item: np.ndarray,
    ts: np.ndarray,
    rating: np.ndarray,
    n_users: int,
    n_items: int,
) -> LeaveOneOut:
    """Один самый свежий айтем каждого пользователя уходит в test.

    Сортировка (user, ts, item) делает результат детерминированным при
    одинаковых timestamp: побеждает больший item id.
    """
    user = np.asarray(user, dtype=np.int32)
    item = np.asarray(item, dtype=np.int32)
    ts = np.asarray(ts, dtype=np.int64)
    rating = np.asarray(rating, dtype=np.float32)
    if not (len(user) == len(item) == len(ts) == len(rating)):
        raise ValueError("event arrays must have equal length")
    if len(user) == 0:
        raise ValueError("empty event log")

    order = np.lexsort((item, ts, user))
    u, i, t, r = user[order], item[order], ts[order], rating[order]

    # Последняя позиция каждого пользователя: смена user id в отсортированном массиве.
    last_pos = np.r_[np.flatnonzero(np.diff(u)), len(u) - 1]
    is_test = np.zeros(len(u), dtype=bool)
    is_test[last_pos] = True

    return LeaveOneOut(
        train_user=u[~is_test],
        train_item=i[~is_test],
        train_ts=t[~is_test],
        train_rating=r[~is_test],
        test_user=u[is_test],
        test_item=i[is_test],
        test_ts=t[is_test],
        test_rating=r[is_test],
        n_users=int(n_users),
        n_items=int(n_items),
    )


def random_leave_one_out(
    user: np.ndarray,
    item: np.ndarray,
    ts: np.ndarray,
    rating: np.ndarray,
    n_users: int,
    n_items: int,
    seed: int = 0,
) -> LeaveOneOut:
    """ЛОМАЕТ сплит: тот же один held-out item, но выбранный случайно.

    Пересечения train/test нет, зато test может оказаться в прошлом —
    ровно то, что должен поймать check_test_in_future.
    """
    rng = np.random.default_rng(seed)
    user = np.asarray(user, dtype=np.int32)
    order = np.lexsort((np.asarray(item), np.asarray(ts), user))
    u, i, t, r = (
        np.asarray(user)[order],
        np.asarray(item, dtype=np.int32)[order],
        np.asarray(ts, dtype=np.int64)[order],
        np.asarray(rating, dtype=np.float32)[order],
    )
    last_pos = np.r_[np.flatnonzero(np.diff(u)), len(u) - 1]
    starts = np.r_[0, last_pos[:-1] + 1]
    picks = np.array([rng.integers(s, e + 1) for s, e in zip(starts, last_pos)], dtype=np.int64)

    is_test = np.zeros(len(u), dtype=bool)
    is_test[picks] = True
    return LeaveOneOut(
        train_user=u[~is_test],
        train_item=i[~is_test],
        train_ts=t[~is_test],
        train_rating=r[~is_test],
        test_user=u[is_test],
        test_item=i[is_test],
        test_ts=t[is_test],
        test_rating=r[is_test],
        n_users=int(n_users),
        n_items=int(n_items),
        is_temporal=False,
    )


def random_fraction_split(
    user: np.ndarray,
    item: np.ndarray,
    ts: np.ndarray,
    rating: np.ndarray,
    n_users: int,
    n_items: int,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> LeaveOneOut:
    """ЛОМАЕТ сплит сильнее: случайные test-события, включая будущие/прошлые.

    Нужен, чтобы проверить детектор пересечения train/test (одного held-out
    на пользователя тут нет, часть test может совпасть с train по паре).
    """
    rng = np.random.default_rng(seed)
    n = len(user)
    is_test = rng.random(n) < float(test_fraction)
    if not is_test.any():
        is_test[rng.integers(0, n)] = True
    user = np.asarray(user, dtype=np.int32)
    item = np.asarray(item, dtype=np.int32)
    ts = np.asarray(ts, dtype=np.int64)
    rating = np.asarray(rating, dtype=np.float32)

    # Для честности детектора пересечения: часть пользователей получит несколько
    # held-out событий, в том числе таких, что остались в train.
    return LeaveOneOut(
        train_user=user[~is_test],
        train_item=item[~is_test],
        train_ts=ts[~is_test],
        train_rating=rating[~is_test],
        test_user=user[is_test],
        test_item=item[is_test],
        test_ts=ts[is_test],
        test_rating=rating[is_test],
        n_users=int(n_users),
        n_items=int(n_items),
        is_temporal=False,
    )


# --------------------------------------------------------------------------
# Проверки утечки. Возвращают список человекочитаемых нарушений: пусто == ок.
# --------------------------------------------------------------------------


def check_no_overlap(
    train_user: np.ndarray,
    train_item: np.ndarray,
    test_user: np.ndarray,
    test_item: np.ndarray,
) -> List[str]:
    """Ни одна test-пара (user, item) не должна встречаться в train."""
    violations: List[str] = []
    if len(test_user) == 0 or len(train_user) == 0:
        return violations
    n_items = int(max(np.max(train_item), np.max(test_item))) + 1
    train_keys = np.asarray(train_user, dtype=np.int64) * n_items + np.asarray(train_item, dtype=np.int64)
    test_keys = np.asarray(test_user, dtype=np.int64) * n_items + np.asarray(test_item, dtype=np.int64)
    common = np.intersect1d(train_keys, test_keys, assume_unique=False)
    if common.size:
        key = int(common[0])
        violations.append(
            f"{int(common.size)} test-пар(ы) присутствуют в train "
            f"(например user={key // n_items}, item={key % n_items})"
        )
    return violations


def check_test_in_future(
    train_user: np.ndarray,
    train_ts: np.ndarray,
    test_user: np.ndarray,
    test_ts: np.ndarray,
    n_users: int,
) -> List[str]:
    """Каждый test timestamp должен быть >= последнего train timestamp юзера."""
    violations: List[str] = []
    if len(train_user) == 0 or len(test_user) == 0:
        return ["пустой train или test"]
    last_train = np.full(n_users, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(last_train, train_user.astype(np.int64), train_ts.astype(np.int64))
    bad = test_ts.astype(np.int64) < last_train[test_user.astype(np.int64)]
    if bad.any():
        first = int(np.flatnonzero(bad)[0])
        violations.append(
            f"{int(bad.sum())} test-событий лежат в прошлом относительно train "
            f"(user={int(test_user[first])}, test_ts={int(test_ts[first])}, "
            f"last_train_ts={int(last_train[int(test_user[first])])})"
        )
    return violations


def popularity(counts_train: np.ndarray, counts_all: np.ndarray) -> List[str]:
    """Popularity, которой пользуется бейзлайн, должна быть train-only.

    Инвариант: поэлементно counts_train <= counts_all, и векторы НЕ совпадают
    (иначе в counts_train попали held-out события). Проверка срабатывает и на
    «popularity по всему таймлайну» — это и есть самая частая утечка в recsys.
    """
    violations: List[str] = []
    counts_train = np.asarray(counts_train, dtype=np.int64)
    counts_all = np.asarray(counts_all, dtype=np.int64)
    if counts_train.shape != counts_all.shape:
        return ["длины count-векторов не совпадают"]
    if np.any(counts_train > counts_all):
        violations.append(
            "popularity(train) больше popularity(полный таймлайн) — так не бывает, "
            "значит вектор посчитан не по train"
        )
    if np.array_equal(counts_train, counts_all):
        violations.append(
            "popularity(train) совпадает с popularity(полный таймлайн): held-out события попали в popularity"
        )
    return violations


def run_all_checks(
    split: LeaveOneOut,
    train_counts: np.ndarray,
    counts_all: np.ndarray,
) -> Dict[str, List[str]]:
    """Полный прогон инвариантов. Пустые списки во всех ключах == сплит честный."""
    return {
        "no_overlap": check_no_overlap(
            split.train_user, split.train_item, split.test_user, split.test_item
        ),
        "test_in_future": check_test_in_future(
            split.train_user, split.train_ts, split.test_user, split.test_ts, split.n_users
        ),
        "popularity_train_only": popularity(train_counts, counts_all),
    }


def to_csr(
    user: np.ndarray,
    item: np.ndarray,
    values: Optional[np.ndarray],
    n_users: int,
    n_items: int,
) -> csr_matrix:
    """COO -> CSR. Единственное место, где строится user×item матрица."""
    if values is None:
        values = np.ones(len(user), dtype=np.float32)
    return csr_matrix(
        (np.asarray(values, dtype=np.float32), (user.astype(np.int32), item.astype(np.int32))),
        shape=(int(n_users), int(n_items)),
        dtype=np.float32,
    )


def sparse_footprint(matrix: csr_matrix) -> int:
    """Байты, которые реально занимают данные/индексы CSR (не плотный эквивалент)."""
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def split_summary(split: LeaveOneOut) -> Dict[str, float]:
    return {
        "train_events": int(len(split.train_user)),
        "test_events": int(len(split.test_user)),
        "test_users": int(len(np.unique(split.test_user))),
        "train_ts_max": int(split.train_ts.max()) if len(split.train_ts) else 0,
        "test_ts_max": int(split.test_ts.max()) if len(split.test_ts) else 0,
        "is_temporal": bool(split.is_temporal),
    }
