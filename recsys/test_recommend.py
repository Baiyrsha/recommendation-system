# -*- coding: utf-8 -*-
"""recsys/test_recommend.py — контракт сервинга поверх pickle-артефакта.

Проверяется то, что реально увидит `/recommend`:

  * для известного пользователя — ровно n валидных айтемов, без дублей и без
    уже виденного в train (главная претензия к «популярным полкам»);
  * для неизвестного — cold_start=True и train-only popularity, а не 500/пусто;
  * артефакт — разреженный (seen CSR) и зарегистрирован как pkl.

Тесты пропускаются, если артефакта нет (`make eval` не запускали).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from recsys import recommend


@pytest.fixture(scope="module")
def rec() -> recommend.Recommender:
    path = recommend.default_artifact_path()
    if not path.exists():
        pytest.skip(f"нет артефакта {path}: сначала `make eval`")
    return recommend.Recommender.load(path)


def _seen_indices(rec: recommend.Recommender, user_idx: int) -> np.ndarray:
    lo, hi = rec.seen.indptr[user_idx], rec.seen.indptr[user_idx + 1]
    return rec.seen.indices[lo:hi]


def test_known_user_payload_is_valid(rec: recommend.Recommender) -> None:
    user_internal = int(np.flatnonzero(np.diff(rec.seen.indptr) >= 5)[0])
    user_id = int(rec.user_ids[user_internal])
    payload = rec.recommend(user_id, n=10)

    assert payload["user_id"] == user_id
    assert payload["cold_start"] is False
    assert payload["fallback"] == "als"
    assert payload["n"] == 10
    rows = payload["recommendations"]
    assert [r["rank"] for r in rows] == list(range(1, 11))

    ids = [int(r["item_id"]) for r in rows]
    assert len(set(ids)) == len(ids), "в выдаче есть дубли"

    seen = set(int(i) for i in _seen_indices(rec, user_internal))
    assert not (set(ids) & seen), "выдача содержит уже виденные в train айтемы"

    # item_id из ответа существует в каталоге и имеет осмысленный заголовок.
    positions = np.searchsorted(rec.item_ids, np.asarray(ids, dtype=np.int64))
    assert np.array_equal(rec.item_ids[positions], np.asarray(ids, dtype=np.int64))
    assert all(rows[k]["title"] for k in range(len(rows)))


def test_unknown_user_falls_back_to_popularity(rec: recommend.Recommender) -> None:
    unknown = int(rec.user_ids.max()) + 10_000
    payload = rec.recommend(unknown, n=10)
    assert payload["cold_start"] is True
    assert payload["fallback"] == "popularity"
    assert payload["n"] == 10
    ids = [int(r["item_id"]) for r in payload["recommendations"]]
    popular = [int(rec.item_ids[i]) for i in rec.popular_items(10).tolist()]
    assert ids == popular, "cold-start обязан отдавать train-only popularity"


def test_n_is_bounded_by_catalogue(rec: recommend.Recommender) -> None:
    payload = rec.recommend(int(rec.user_ids[0]), n=len(rec.item_ids))
    ids = [int(r["item_id"]) for r in payload["recommendations"]]
    assert 0 < len(ids) <= len(rec.item_ids)
    assert len(set(ids)) == len(ids)


def test_artifact_is_sparse_and_registered_as_pkl(rec: recommend.Recommender) -> None:
    seen = rec.artifact["seen"]
    assert isinstance(seen, csr_matrix) and seen.format == "csr"
    assert seen.nnz == rec.artifact["meta"]["n_train_interactions"]

    meta_path = recommend.default_meta_path()
    assert meta_path.exists(), "нет meta.json рядом с model.pkl"
    card = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    assert card["type"] == "pkl"
    assert card["framework"] == "implicit"
    assert card["task"] == "ranking"
    assert card["metric"] == "recall@10"
