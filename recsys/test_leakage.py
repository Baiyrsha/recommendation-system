# -*- coding: utf-8 -*-
"""recsys/test_leakage.py — инварианты честного временного сплита.

Обычный прогон (floor):
    python -m pytest recsys/test_leakage.py -q        -> green

Демонстрация, что проверки НЕ фиктивны (это тоже часть задания):
    RECSYS_LEAKY=random_loo      python -m pytest recsys/test_leakage.py -q   -> red
    RECSYS_LEAKY=random_fraction python -m pytest recsys/test_leakage.py -q   -> red

Три инварианта:
  1. ни одна test-пара (user, item) не встречается в train;
  2. каждый test timestamp >= последнего train timestamp этого пользователя;
  3. popularity, на которой стоит бейзлайн, посчитана только по train.

Плюс отдельные тесты-детекторы: они строят заведомо утёкшие сплиты и
требуют, чтобы проверки их поймали. Так «тест, который не умеет падать»
невозможно протащить: даже в зелёном прогоне детекторы доказывают, что
нарушения распознаются.
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pytest

from recsys import baseline, data, split

LEAKY = os.getenv("RECSYS_LEAKY", "").strip()
DATA_READY = (data.raw_dir() / "ratings.dat").exists()


def _require_data() -> None:
    if not DATA_READY:
        pytest.skip("нет data/ml-1m/ratings.dat — сначала `make data`")


@pytest.fixture(scope="module")
def ds() -> data.Dataset:
    """Датасет, собранный ровно тем кодом, который поедет в прод.

    RECSYS_LEAKY=1 подменяет сплит на сломанный — тогда честные проверки ниже
    обязаны упасть (см. докстринг модуля).
    """
    _require_data()
    return data.build_dataset(leaky=LEAKY or None)


@pytest.fixture(scope="module")
def counts_all(ds: data.Dataset) -> np.ndarray:
    """Счётчики по ВСЕМУ таймлайну (train+test) — только для проверки инварианта 3."""
    ratings = data.load_ratings()
    u_map: Dict[int, int] = {int(u): k for k, u in enumerate(ds.user_ids)}
    i_map: Dict[int, int] = {int(i): k for k, i in enumerate(ds.item_ids)}
    counts = np.zeros(ds.n_items, dtype=np.int64)
    for u, i in zip(ratings["user"].tolist(), ratings["item"].tolist()):
        ui = u_map.get(int(u))
        ii = i_map.get(int(i))
        if ui is not None and ii is not None:
            counts[ii] += 1
    return counts


# --------------------------------------------------------------------------
# Инвариант 1: пересечения train/test нет
# --------------------------------------------------------------------------


def test_no_train_test_overlap(ds: data.Dataset) -> None:
    violations = split.check_no_overlap(ds.train_coo()[0], ds.train_coo()[1], ds.test_user, ds.test_item)
    assert violations == [], f"утечка по парам (user, item): {violations}"

    # Явная проверка на уровне CSR: held-out пары нет в матрице train.
    train = ds.train.tocsr()
    for u, i in zip(ds.test_user[:500].tolist(), ds.test_item[:500].tolist()):
        row = train.indices[train.indptr[u] : train.indptr[u + 1]]
        assert i not in row, f"held-out item {i} найден в train-строке пользователя {u}"


# --------------------------------------------------------------------------
# Инвариант 2: held-out событие лежит в будущем относительно train
# --------------------------------------------------------------------------


def test_held_out_is_in_future(ds: data.Dataset) -> None:
    violations = split.check_test_in_future(
        ds.train_coo()[0], ds.train_ts, ds.test_user, ds.test_ts, ds.n_users
    )
    assert violations == [], f"будущее подглядывает в train: {violations}"

    # Прямая проверка через ds.train_last_ts — тем же полем пользуется eval.
    behind = ds.test_ts < ds.train_last_ts[ds.test_user]
    assert not behind.any(), (
        f"{int(behind.sum())} held-out событий старше последнего train-события "
        f"своего пользователя"
    )


def test_one_held_out_per_user(ds: data.Dataset) -> None:
    users, counts = np.unique(ds.test_user, return_counts=True)
    assert (counts == 1).all(), "leave-last-ONE-out нарушен: у части пользователей != 1 test-события"
    assert len(users) == len(ds.test_user)
    # У eval-пользователя обязано быть >= min_user train-взаимодействий.
    train_rows = np.diff(ds.train.indptr)
    assert (train_rows[users] >= data.MIN_USER_INTERACTIONS).all(), (
        "в eval попал пользователь с недостаточным train-историей"
    )


# --------------------------------------------------------------------------
# Инвариант 3: popularity только по train
# --------------------------------------------------------------------------


def test_popularity_is_train_only(ds: data.Dataset, counts_all: np.ndarray) -> None:
    counts_train = baseline.popularity_counts(ds.train)

    expected = np.bincount(ds.train.indices, minlength=ds.n_items).astype(np.int64)
    assert np.array_equal(counts_train, expected), (
        "бейзлайн считает popularity не по train-матрице: counts_train != bincount(train)"
    )
    violations = split.popularity(counts_train, counts_all)
    assert violations == [], f"popularity видит тест: {violations}"
    assert (counts_train <= counts_all).all()
    assert not np.array_equal(counts_train, counts_all), (
        "counts_train совпали с полным таймлайном — held-out события попали в popularity"
    )


# --------------------------------------------------------------------------
# Агрегированная проверка (то, что дергает eval.py перед расчётом метрик)
# --------------------------------------------------------------------------


def test_honest_split_passes_all_checks(ds: data.Dataset, counts_all: np.ndarray) -> None:
    report = split.run_all_checks(ds.as_loo(), baseline.popularity_counts(ds.train), counts_all)
    for name, violations in report.items():
        assert violations == [], f"{name}: {violations}"


# --------------------------------------------------------------------------
# Тесты-детекторы: строим заведомо утёкшие сплиты и требуем, чтобы их поймали
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def leaky_random_loo() -> data.Dataset:
    _require_data()
    return data.build_dataset(leaky="random_loo")


@pytest.fixture(scope="module")
def leaky_fraction() -> data.Dataset:
    _require_data()
    return data.build_dataset(leaky="random_fraction")


def test_detector_catches_random_loo(leaky_random_loo: data.Dataset) -> None:
    """Случайный held-out item почти всегда из прошлого — проверка обязана сработать."""
    ds = leaky_random_loo
    violations = split.check_test_in_future(
        ds.train_coo()[0], ds.train_ts, ds.test_user, ds.test_ts, ds.n_users
    )
    assert violations, "детектор НЕ заметил random leave-one-out: тест утечки бесполезен"


def test_detector_catches_random_fraction(leaky_fraction: data.Dataset) -> None:
    """Случайный split ломает временной порядок и LLOO — оба нарушения обязаны ловиться."""
    ds = leaky_fraction
    temporal = split.check_test_in_future(
        ds.train_coo()[0], ds.train_ts, ds.test_user, ds.test_ts, ds.n_users
    )
    assert temporal, "детектор НЕ заметил random split по времени"
    _, per_user = np.unique(ds.test_user, return_counts=True)
    assert (per_user > 1).any(), "random split обязан давать нескольким пользователям >1 test-события"


def test_detector_catches_overlap() -> None:
    """Детектор пересечения пар проверяется на синтетическом утёкшем примере."""
    train_user = np.array([0, 0, 1], dtype=np.int32)
    train_item = np.array([0, 1, 2], dtype=np.int32)
    test_user = np.array([0, 1], dtype=np.int32)
    test_item = np.array([1, 2], dtype=np.int32)  # обе пары уже есть в train
    violations = split.check_no_overlap(train_user, train_item, test_user, test_item)
    assert violations, "детектор НЕ поймал test-пары, присутствующие в train"


def test_detector_catches_whole_timeline_popularity(ds: data.Dataset, counts_all: np.ndarray) -> None:
    """Popularity, посчитанная по всему таймлайну, должна помечаться как утечка."""
    violations = split.popularity(counts_all, counts_all)
    assert violations, "детектор НЕ поймал popularity по всему таймлайну"
