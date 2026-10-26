# -*- coding: utf-8 -*-
"""recsys/data.py — MovieLens-1M -> scipy.sparse.csr_matrix.

Что здесь происходит:
  1. `python -m recsys.data download` качает ml-1m.zip и распаковывает в data/ml-1m/.
  2. ratings.dat фильтруется по порогу позитива (rating >= 4 по умолчанию).
  3. Пользовательские/айтемные id переиндексируются в 0..N-1.
  4. Делается temporal leave-last-one-out (recsys/split.py).
  5. Фильтр «слишком мало взаимодействий» применяется ТОЛЬКО по train-счётчикам
     (тест не участвует в определении каталога), итерированно до стабилизации.
  6. Собирается CSR-матрица train. Плотная user×item матрица не создаётся никогда.

Всё, что нужно для честности метрик, фиксируется в Dataset.stats:
сколько событий/пользователей/айтемов отброшено и на каком шаге.
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix, coo_matrix

from recsys import split as splitlib

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("RECSYS_DATA_DIR", str(ROOT / "data")))
ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
RAW_FILES = ("ratings.dat", "movies.dat", "users.dat")
EXPECTED_RAW_RATINGS = 1_000_209

POSITIVE_THRESHOLD = 4.0
MIN_USER_INTERACTIONS = 5
MIN_ITEM_INTERACTIONS = 5
SEED = 42


@dataclass
class Dataset:
    """Всё, что видят bейзлайн / модель / eval. Никаких плотных матриц."""

    train: csr_matrix  # (n_users, n_items) float32, 1.0 == позитив
    user_ids: np.ndarray  # исходные MovieLens user id, отсортированы
    item_ids: np.ndarray  # исходные MovieLens movie id, отсортированы
    titles: List[str]
    genres: List[str]
    test_user: np.ndarray  # внутренний индекс пользователя (по одному на юзера)
    test_item: np.ndarray  # внутренний индекс айтема
    test_ts: np.ndarray
    test_rating: np.ndarray
    train_ts: np.ndarray  # timestamps train-событий, выровнены с train_coo()
    train_rating: np.ndarray  # оценки train-событий, выровнены с train_coo()
    train_last_ts: np.ndarray  # последний train timestamp каждого пользователя
    stats: Dict[str, float] = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return int(self.train.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.train.shape[1])

    def train_coo(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        coo = self.train.tocoo()
        return coo.row.astype(np.int32), coo.col.astype(np.int32), coo.data

    def as_loo(self) -> "splitlib.LeaveOneOut":
        """Dataset -> LeaveOneOut, чтобы гонять проверки утечки на том же объекте."""
        user, item, values = self.train_coo()
        return splitlib.LeaveOneOut(
            train_user=user,
            train_item=item,
            train_ts=self.train_ts,
            train_rating=self.train_rating,
            test_user=self.test_user,
            test_item=self.test_item,
            test_ts=self.test_ts,
            test_rating=self.test_rating,
            n_users=self.n_users,
            n_items=self.n_items,
            is_temporal=True,
        )

    def summary(self) -> Dict[str, float]:
        return dict(self.stats)


# --------------------------------------------------------------------------
# Загрузка сырых данных
# --------------------------------------------------------------------------


def raw_dir() -> Path:
    return DATA_DIR / "ml-1m"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.2f} / {total / 1e6:6.2f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def ensure_data(force: bool = False) -> Path:
    """Идемпотентно гарантирует наличие data/ml-1m/{ratings,movies,users}.dat."""
    d = raw_dir()
    if not force and all((d / f).exists() and (d / f).stat().st_size > 0 for f in RAW_FILES):
        print(f"[data] уже распаковано: {d}")
        return d
    d.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR / "ml-1m.zip"
    if force or not archive.exists() or archive.stat().st_size < 1_000_000:
        print(f"[data] скачиваю {ML1M_URL}")
        _download(ML1M_URL, archive)
    print(f"[data] распаковываю {archive.name}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(DATA_DIR)
    missing = [f for f in RAW_FILES if not (d / f).exists()]
    if missing:
        raise SystemExit(f"[data] после распаковки нет файлов: {missing}")
    print(f"[data] готово: {d}")
    return d


def load_ratings(min_rating: float = POSITIVE_THRESHOLD) -> Dict[str, np.ndarray]:
    """ratings.dat -> позитивные события (implicit feedback) + сырые счётчики."""
    path = raw_dir() / "ratings.dat"
    if not path.exists():
        raise SystemExit(f"[data] нет {path}: сначала `make data`")
    user: List[int] = []
    item: List[int] = []
    rating: List[float] = []
    ts: List[int] = []
    with path.open("r", encoding="latin-1") as fh:
        for line in fh:
            if not line.strip():
                continue
            u, i, r, t = line.rstrip("\n").split("::")
            user.append(int(u))
            item.append(int(i))
            rating.append(float(r))
            ts.append(int(t))
    arrays = {
        "user": np.asarray(user, dtype=np.int32),
        "item": np.asarray(item, dtype=np.int32),
        "rating": np.asarray(rating, dtype=np.float32),
        "ts": np.asarray(ts, dtype=np.int64),
    }
    mask = arrays["rating"] >= float(min_rating)
    arrays["raw_n_ratings"] = np.asarray(len(arrays["rating"]), dtype=np.int64)
    for key in ("user", "item", "rating", "ts"):
        arrays[key] = arrays[key][mask]
    return arrays


def load_movies() -> Tuple[Dict[int, str], Dict[int, str]]:
    path = raw_dir() / "movies.dat"
    titles: Dict[int, str] = {}
    genres: Dict[int, str] = {}
    with path.open("r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("::")
            if len(parts) < 3:
                continue
            mid = int(parts[0])
            titles[mid] = "::".join(parts[1:-1]) if len(parts) > 3 else parts[1]
            genres[mid] = parts[-1]
    return titles, genres


# --------------------------------------------------------------------------
# Сборка датасета
# --------------------------------------------------------------------------


def _make_split(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    ts: np.ndarray,
    rating: np.ndarray,
    n_users: int,
    n_items: int,
    leaky: Optional[str] = None,
    seed: int = SEED,
) -> splitlib.LeaveOneOut:
    """Одна точка входа для сплита: честный LLOO или намеренно сломанный.

    `leaky` включается ТОЛЬКО из тестов и из RECSYS_LEAKY=1 (демонстрация,
    что проверки утечки умеют падать). Продакшн-путь — leaky=None.
    """
    if leaky == "random_loo":
        return splitlib.random_leave_one_out(user_idx, item_idx, ts, rating, n_users, n_items, seed=seed)
    if leaky == "random_fraction":
        return splitlib.random_fraction_split(user_idx, item_idx, ts, rating, n_users, n_items, seed=seed)
    if leaky not in (None, "", "0"):
        raise ValueError(f"unknown leaky mode: {leaky}")
    return splitlib.temporal_leave_one_out(user_idx, item_idx, ts, rating, n_users, n_items)


def build_dataset(
    min_rating: float = POSITIVE_THRESHOLD,
    min_user: int = MIN_USER_INTERACTIONS,
    min_item: int = MIN_ITEM_INTERACTIONS,
    leaky: Optional[str] = None,
    seed: int = SEED,
) -> Dataset:
    t0 = time.perf_counter()
    ratings = load_ratings(min_rating)
    raw_n = int(ratings["raw_n_ratings"])
    pos_users = ratings["user"]
    pos_items = ratings["item"]

    user_ids, user_idx = np.unique(pos_users, return_inverse=True)
    item_ids, item_idx = np.unique(pos_items, return_inverse=True)
    n_users_raw, n_items_raw = len(user_ids), len(item_ids)

    loo = _make_split(
        user_idx.astype(np.int32),
        item_idx.astype(np.int32),
        ratings["ts"],
        ratings["rating"],
        n_users_raw,
        n_items_raw,
        leaky=leaky,
        seed=seed,
    )

    # --- фильтрация ТОЛЬКО по train-счётчикам, до неподвижной точки -----------
    keep_u = np.ones(n_users_raw, dtype=bool)
    keep_i = np.ones(n_items_raw, dtype=bool)
    rounds = 0
    while True:
        present = keep_u[loo.train_user] & keep_i[loo.train_item]
        user_counts = np.bincount(loo.train_user[present], minlength=n_users_raw)
        item_counts = np.bincount(loo.train_item[present], minlength=n_items_raw)
        next_u = keep_u & (user_counts >= int(min_user))
        next_i = keep_i & (item_counts >= int(min_item))
        rounds += 1
        if np.array_equal(next_u, keep_u) and np.array_equal(next_i, keep_i):
            break
        keep_u, keep_i = next_u, next_i
        if rounds >= 10:  # защита от бесконечного цикла, на реальных данных не срабатывает
            break

    u_remap = np.full(n_users_raw, -1, dtype=np.int32)
    u_remap[keep_u] = np.arange(int(keep_u.sum()), dtype=np.int32)
    i_remap = np.full(n_items_raw, -1, dtype=np.int32)
    i_remap[keep_i] = np.arange(int(keep_i.sum()), dtype=np.int32)

    train_mask = keep_u[loo.train_user] & keep_i[loo.train_item]
    train_user = u_remap[loo.train_user[train_mask]]
    train_item = i_remap[loo.train_item[train_mask]]
    train_ts_events = loo.train_ts[train_mask].astype(np.int64)
    train_rating_events = loo.train_rating[train_mask].astype(np.float32)
    train = splitlib.to_csr(
        train_user,
        train_item,
        np.ones(len(train_user), dtype=np.float32),
        int(keep_u.sum()),
        int(keep_i.sum()),
    )
    train.sort_indices()

    # train_ts должен быть выровнен с каноническим порядком CSR (row-major),
    # иначе проверки временного инварианта сравнивают не те пары.
    _coo = train.tocoo()
    key_events = train_user.astype(np.int64) * int(keep_i.sum()) + train_item
    order = np.argsort(key_events, kind="stable")
    key_sorted = key_events[order]
    ts_sorted = train_ts_events[order]
    key_csr = _coo.row.astype(np.int64) * int(keep_i.sum()) + _coo.col.astype(np.int64)
    pos = np.searchsorted(key_sorted, key_csr)
    if not np.array_equal(key_sorted[pos], key_csr):
        raise RuntimeError("не удалось выровнять timestamps train по CSR-порядку")
    train_ts = ts_sorted[pos]
    train_rating = train_rating_events[order][pos]

    test_mask = keep_u[loo.test_user] & keep_i[loo.test_item]
    test_user = u_remap[loo.test_user[test_mask]]
    test_item = i_remap[loo.test_item[test_mask]]
    test_ts = loo.test_ts[test_mask]
    test_rating = loo.test_rating[test_mask]

    n_users = int(keep_u.sum())
    n_items = int(keep_i.sum())
    train_last_ts = np.full(n_users, -1, dtype=np.int64)
    np.maximum.at(train_last_ts, train_user.astype(np.int64), loo.train_ts[train_mask].astype(np.int64))

    movie_titles, movie_genres = load_movies()
    kept_movie_ids = item_ids[keep_i]
    titles = [movie_titles.get(int(m), f"movie {int(m)}") for m in kept_movie_ids]
    genres = [movie_genres.get(int(m), "") for m in kept_movie_ids]

    nnz = int(train.nnz)
    stats: Dict[str, float] = {
        "raw_ratings": raw_n,
        "positive_threshold": float(min_rating),
        "positive_events": int(len(ratings["user"])),
        "events_dropped_by_threshold": raw_n - int(len(ratings["user"])),
        "users_raw": int(n_users_raw),
        "items_raw": int(n_items_raw),
        "users_kept": n_users,
        "items_kept": n_items,
        "users_dropped_by_min_interactions": int(n_users_raw - n_users),
        "items_dropped_by_min_interactions": int(n_items_raw - n_items),
        "min_user_interactions": int(min_user),
        "min_item_interactions": int(min_item),
        "filter_rounds": int(rounds),
        "nnz_train": nnz,
        "sparse_footprint_bytes": splitlib.sparse_footprint(train),
        "density_train": float(nnz / (n_users * n_items)) if n_users and n_items else 0.0,
        "test_events": int(len(test_user)),
        "test_events_dropped": int(len(loo.test_user) - len(test_user)),
        "eval_users": int(len(np.unique(test_user))),
        "leaky": str(leaky) if leaky else "",
        "build_seconds": round(time.perf_counter() - t0, 3),
        "seed": int(seed),
    }
    # Проверка, что LLOO действительно один held-out на пользователя.
    stats["test_events_per_user"] = (
        float(len(test_user) / max(1, len(np.unique(test_user)))) if len(test_user) else 0.0
    )

    return Dataset(
        train=train,
        user_ids=user_ids[keep_u],
        item_ids=item_ids[keep_i],
        titles=titles,
        genres=genres,
        test_user=test_user.astype(np.int32),
        test_item=test_item.astype(np.int32),
        test_ts=test_ts.astype(np.int64),
        test_rating=test_rating.astype(np.float32),
        train_ts=train_ts,
        train_rating=train_rating,
        train_last_ts=train_last_ts,
        stats=stats,
    )


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "download"
    if cmd == "download":
        ensure_data()
        ratings = load_ratings()
        print(
            f"[data] сырых оценок: {int(ratings['raw_n_ratings'])}, "
            f"позитивов (rating>={POSITIVE_THRESHOLD:g}): {len(ratings['user'])}, "
            f"пользователей: {len(np.unique(ratings['user']))}, "
            f"фильмов: {len(np.unique(ratings['item']))}"
        )
        return 0
    if cmd == "stats":
        ensure_data()
        ds = build_dataset()
        for k, v in ds.stats.items():
            print(f"  {k}: {v}")
        print(f"[data] train: {ds.train.shape}, nnz={ds.train.nnz}")
        return 0
    print(f"usage: python -m recsys.data [download|stats] (got {cmd!r})", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
