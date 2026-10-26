# -*- coding: utf-8 -*-
"""recsys/recommend.py — top-N, cold-start fallback и артефакт модели.

Один и тот же код ранжирования используют и eval, и FastAPI-роут /recommend:
иначе метрики меряют не то, что реально отдаётся пользователю.

Артефакт (`models/recommender/1.0.0/model.pkl`) — обычный pickle со словарём
numpy/scipy-объектов: факторы ALS, id-мапы, заголовки, train-only popularity и
CSR train-матрица для фильтра «не показывать уже виденное». Объект implicit в
pickle НЕ кладём: контейнеру тогда не нужен implicit, а факторы работают
одинаково на Windows-хосте и в linux/arm64.

Cold-start: пользователя нет в train-мапе -> отдаём train-only popularity
(та же «популярная полка», что и бейзлайн). Пустого списка и 500-ки нет.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from recsys import baseline

if TYPE_CHECKING:  # только для тайпчекеров: serving не должен тянуть implicit
    from recsys.data import Dataset
    from recsys.model import TrainedModel

ARTIFACT_FORMAT = "recsys-als-artifact-v1"
DEFAULT_N = 10
SCORE_BLOCK = 512  # пользователей за раз: scores = 512 x n_items float32 ~ 6.4 MB

ROOT = Path(__file__).resolve().parents[1]


def models_root() -> Path:
    return Path(os.getenv("MODELS_ROOT", str(ROOT / "models")))


def default_artifact_path() -> Path:
    return Path(
        os.getenv(
            "RECSYS_MODEL_PATH",
            str(models_root() / "recommender" / "1.0.0" / "model.pkl"),
        )
    )


# --------------------------------------------------------------------------
# Ранжирование
# --------------------------------------------------------------------------


def top_n_from_scores(scores: np.ndarray, n: int) -> np.ndarray:
    """Топ-n индексов по убыванию score; тай-брейк по индексу; -inf отбрасывается."""
    scores = np.asarray(scores)
    finite = np.isfinite(scores)
    available = int(finite.sum())
    out = np.full(n, -1, dtype=np.int32)
    if available == 0:
        return out
    k = min(int(n), available)
    if k < scores.shape[0]:
        candidates = np.argpartition(-scores, k - 1)[: max(k * 2, k + 8)]
        candidates = candidates[finite[candidates]]
        candidates = candidates[np.argsort(-scores[candidates], kind="stable")][:k]
    else:
        candidates = np.flatnonzero(finite)
        candidates = candidates[np.argsort(-scores[candidates], kind="stable")][:k]
    # детерминированный тай-брейк по item index при равных score
    ordered = sorted(
        ((float(scores[i]), int(i)) for i in candidates),
        key=lambda pair: (-pair[0], pair[1]),
    )[:k]
    out[: len(ordered)] = [i for _, i in ordered]
    return out


def rank_users(
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    users: np.ndarray,
    seen: Optional[csr_matrix] = None,
    n: int = DEFAULT_N,
    item_penalty: Optional[np.ndarray] = None,
    block: int = SCORE_BLOCK,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top-n для набора внутренних индексов пользователей.

    Возвращает (items[n_users, n], scores[n_users, n]); позиции без кандидата = -1.
    Скоринг блочный: полная матрица user×item никогда не материализуется.
    """
    users = np.asarray(users, dtype=np.int64)
    items_out = np.full((len(users), int(n)), -1, dtype=np.int32)
    scores_out = np.zeros((len(users), int(n)), dtype=np.float32)
    if len(users) == 0:
        return items_out, scores_out

    penalty = None
    if item_penalty is not None:
        penalty = np.asarray(item_penalty, dtype=np.float32)
        if penalty.shape[0] != item_factors.shape[0]:
            raise ValueError("item_penalty должен быть длиной n_items")
        penalty = np.maximum(penalty, 1e-6)

    for start in range(0, len(users), int(block)):
        chunk = users[start : start + int(block)]
        scores = np.asarray(user_factors[chunk] @ item_factors.T, dtype=np.float32)
        if penalty is not None:
            scores = scores / penalty
        for row, user_idx in enumerate(chunk):
            row_scores = scores[row]
            if seen is not None:
                lo, hi = seen.indptr[user_idx], seen.indptr[user_idx + 1]
                if hi > lo:
                    row_scores[seen.indices[lo:hi]] = -np.inf
            picked = top_n_from_scores(row_scores, int(n))
            items_out[start + row] = picked
            valid = picked >= 0
            if valid.any():
                scores_out[start + row, valid] = row_scores[picked[valid]]
    return items_out, scores_out


# --------------------------------------------------------------------------
# Артефакт / Recommender
# --------------------------------------------------------------------------


def build_artifact(
    ds: Dataset,
    trained: TrainedModel,
    penalty_beta: float = 0.0,
    metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Собирает pickle-словарь: всё, что нужно serving'у, и ничего лишнего."""
    counts = baseline.popularity_counts(ds.train)
    popular = baseline.ranked_items(counts).astype(np.int32)
    penalty = None
    if penalty_beta and float(penalty_beta) > 0:
        penalty = ((counts.astype(np.float32) + 1.0) ** float(penalty_beta)).astype(np.float32)

    meta = {
        "format": ARTIFACT_FORMAT,
        "model": "implicit-als",
        "framework": "implicit",
        "task": "ranking",
        "metric": "recall@10",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_users": int(ds.n_users),
        "n_items": int(ds.n_items),
        "n_train_interactions": int(ds.train.nnz),
        "popularity_counts": counts.astype(np.int32),
        "popular": popular,
        "penalty_beta": float(penalty_beta or 0.0),
        "als": asdict(trained.config),
        "als_train_seconds": round(float(trained.train_seconds), 3),
        "train_stats": dict(ds.stats),
        "eval_metrics": dict(metrics or {}),
    }
    return {
        "artifact_format": ARTIFACT_FORMAT,
        "user_factors": trained.user_factors.astype(np.float32),
        "item_factors": trained.item_factors.astype(np.float32),
        "user_ids": ds.user_ids.astype(np.int32),
        "item_ids": ds.item_ids.astype(np.int32),
        "titles": list(ds.titles),
        "genres": list(ds.genres),
        "seen": ds.train,
        "item_penalty": penalty,
        "meta": meta,
    }


def save_artifact(artifact: Dict[str, Any], path: Optional[Path] = None) -> Path:
    path = Path(path or default_artifact_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return path


def default_meta_path(artifact_path: Optional[Path] = None) -> Path:
    """meta.json лежит рядом с весами: models/<name>/<version>/meta.json."""
    return Path(artifact_path or default_artifact_path()).with_name("meta.json")


def save_meta(artifact: Dict[str, Any], path: Optional[Path] = None) -> Path:
    """Регистрационная карточка модели: реестр читает из неё type/framework/task/metric.

    `type: pkl` — принципиально: артефакт не ONNX, и насильно конвертировать его
    в ONNX (AGENTS.md запрещает) не нужно. Реестр по этому полю выбирает loader.
    """
    inner = artifact.get("meta", {})
    path = Path(path or default_meta_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    card: Dict[str, Any] = {
        "type": "pkl",
        "framework": "implicit",
        "task": "ranking",
        "metric": "recall@10",
        "name": "recommender",
        "version": "1.0.0",
        "model": inner.get("model", "implicit-als"),
        "artifact": path.with_name("model.pkl").name,
        "artifact_format": inner.get("format", ARTIFACT_FORMAT),
        "created_utc": inner.get("created_utc"),
        "n_users": inner.get("n_users"),
        "n_items": inner.get("n_items"),
        "n_train_interactions": inner.get("n_train_interactions"),
        "als": inner.get("als"),
        "als_train_seconds": inner.get("als_train_seconds"),
        "penalty_beta": inner.get("penalty_beta"),
        "eval_metrics": dict(inner.get("eval_metrics") or {}),
        "input": "GET /recommend?user_id=<id>&n=10",
        "cold_start": "unknown user_id -> train-only popularity fallback",
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_artifact(path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(path or default_artifact_path())
    if not path.exists():
        raise FileNotFoundError(f"нет артефакта {path}: выполните `make eval` / `make train`")
    with path.open("rb") as fh:
        return pickle.load(fh)


class Recommender:
    """Тонкая обёртка над артефактом: поиск пользователя, top-N, fallback, JSON."""

    def __init__(self, artifact: Dict[str, Any]):
        self.artifact = artifact
        self.user_factors: np.ndarray = artifact["user_factors"]
        self.item_factors: np.ndarray = artifact["item_factors"]
        self.user_ids: np.ndarray = artifact["user_ids"]
        self.item_ids: np.ndarray = artifact["item_ids"]
        self.titles: List[str] = list(artifact["titles"])
        self.genres: List[str] = list(artifact.get("genres", [""] * len(self.titles)))
        self.seen: csr_matrix = artifact["seen"]
        self.item_penalty = artifact.get("item_penalty")
        self.meta: Dict[str, Any] = artifact.get("meta", {})
        self.popular: np.ndarray = artifact["meta"]["popular"]

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Recommender":
        return cls(load_artifact(path))

    # --- поиск пользователя -------------------------------------------------

    def user_index(self, user_id: int) -> Optional[int]:
        """Исходный MovieLens user id -> внутренний индекс (None для cold-start)."""
        try:
            uid = int(user_id)
        except (TypeError, ValueError):
            return None
        pos = int(np.searchsorted(self.user_ids, uid))
        if pos < len(self.user_ids) and int(self.user_ids[pos]) == uid:
            return pos
        return None

    # --- рекомендации -------------------------------------------------------

    def popular_items(self, n: int = DEFAULT_N) -> np.ndarray:
        return self.popular[: int(n)]

    def _pad_with_popular(
        self,
        items: np.ndarray,
        user_idx: Optional[int],
        n: int,
    ) -> np.ndarray:
        """Добить список популярностью, которой пользователь ещё не видел."""
        out = [int(i) for i in items if i >= 0]
        banned = set(out)
        if user_idx is not None:
            lo, hi = self.seen.indptr[user_idx], self.seen.indptr[user_idx + 1]
            banned.update(int(i) for i in self.seen.indices[lo:hi])
        for candidate in self.popular:
            if len(out) >= n:
                break
            cand = int(candidate)
            if cand not in banned:
                out.append(cand)
                banned.add(cand)
        return np.asarray(out[:n], dtype=np.int32)

    def recommend_internal(
        self, user_idx: int, n: int = DEFAULT_N
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Внутренний индекс -> (items, scores, cold_start)."""
        items, scores = rank_users(
            self.user_factors,
            self.item_factors,
            np.asarray([user_idx], dtype=np.int64),
            seen=self.seen,
            n=n,
            item_penalty=self.item_penalty,
        )
        items_row = items[0]
        if (items_row < 0).any():
            items_row = self._pad_with_popular(items_row, user_idx, n)
        return items_row, scores[0][: len(items_row)], False

    def recommend(self, user_id: Any, n: int = DEFAULT_N) -> Dict[str, Any]:
        """Публичный путь: /recommend и cold-start fallback."""
        n = max(0, int(n))
        user_idx = self.user_index(user_id)
        cold_start = user_idx is None
        if cold_start:
            items = self.popular_items(n)
            scores = np.zeros(len(items), dtype=np.float32)
        else:
            items, scores, _ = self.recommend_internal(user_idx, n)

        recommendations = []
        for rank, item_idx in enumerate(items.tolist(), start=1):
            item_idx = int(item_idx)
            if item_idx < 0:
                continue
            recommendations.append(
                {
                    "rank": rank,
                    "item_id": int(self.item_ids[item_idx]),
                    "title": self.titles[item_idx],
                    "score": round(float(scores[rank - 1]), 6) if len(scores) >= rank else None,
                }
            )
        return {
            "user_id": int(user_id) if str(user_id).lstrip("-").isdigit() else user_id,
            "cold_start": bool(cold_start),
            "fallback": "popularity" if cold_start else "als",
            "n": len(recommendations),
            "recommendations": recommendations,
        }
