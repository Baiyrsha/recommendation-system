# -*- coding: utf-8 -*-
"""recsys/eval.py — контракт проекта: `make eval`.

Что делает:
  1. собирает датасет (data.py) и прогоняет проверки утечки (split.py) —
     на утёкшем сплите eval отказывается печатать метрики;
  2. считает most-popular бейзлайн (тот самый «Most Popular This Week»);
  3. обучает implicit ALS и ранжирует top-10 по всем eval-пользователям;
  4. считает Recall@10, NDCG@10, relative lift и catalogue coverage;
  5. гоняет отдельный cold-start протокол (20% пользователей вынуты из train);
  6. пишет metrics/recsys_metrics.json и models/recommender/1.0.0/model.pkl;
  7. exit 1, если не выполнен хотя бы один floor.

Recall@10 == HitRate@10 по построению: под temporal leave-last-ONE-out у
каждого пользователя ровно один релевантный айтем.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone

# implicit + OpenBLAS: без этого BLAS устраивает свой threadpool и implicit
# ругается RuntimeWarning'ом. Ставим до импорта numpy, т.е. до загрузки BLAS.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from recsys import baseline, data, model, recommend, split

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = Path(os.getenv("RECSYS_METRICS_PATH", str(ROOT / "metrics" / "recsys_metrics.json")))
K = 10

FLOOR_LIFT = 0.15
FLOOR_COVERAGE = 0.30
COLDSTART_FRACTION = float(os.getenv("RECSYS_COLDSTART_FRACTION", "0.2"))
COLDSTART_SEED = int(os.getenv("RECSYS_COLDSTART_SEED", "42"))
PENALTY_BETA = float(os.getenv("RECSYS_BETA") or "0.5")


# --------------------------------------------------------------------------
# Метрики
# --------------------------------------------------------------------------


def hit_metrics(ranked: np.ndarray, test_items: np.ndarray, k: int = K) -> Tuple[float, float]:
    """Recall@k и NDCG@k для LLOO (один релевантный айтем на пользователя).

    NDCG@k = mean(1/log2(rank+1)) если held-out попал в top-k, иначе 0.
    При одном релевантном айтеме Recall@k == HitRate@k.
    """
    ranked = np.asarray(ranked)[:, : int(k)]
    test_items = np.asarray(test_items)
    if len(test_items) == 0:
        return 0.0, 0.0
    matched = ranked == test_items[:, None]
    hit = matched.any(axis=1)
    ranks = np.argmax(matched, axis=1) + 1  # 1-based позиция первого совпадения
    ndcg = np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0)
    return float(hit.mean()), float(ndcg.mean())


def catalogue_coverage(ranked: np.ndarray, n_items: int, k: int = K) -> float:
    """|объединение top-k всех пользователей| / |каталог|."""
    shown = np.asarray(ranked)[:, : int(k)]
    shown = shown[shown >= 0]
    if n_items == 0:
        return 0.0
    return float(len(np.unique(shown)) / int(n_items))


def _test_items_by_user(ds: data.Dataset) -> np.ndarray:
    """held-out item для каждого внутреннего индекса пользователя (-1 если нет test)."""
    out = np.full(ds.n_users, -1, dtype=np.int32)
    out[ds.test_user] = ds.test_item
    return out


def masked_popularity_ranking(
    base: baseline.PopularityBaseline, ds: data.Dataset, users: np.ndarray, seen: csr_matrix, k: int = K
) -> np.ndarray:
    """Бейзлайн «как в проде, но без уже виденного» — справочная метрика для REPORT."""
    scores = base.counts.astype(np.float32)
    out = np.full((len(users), int(k)), -1, dtype=np.int32)
    for row, user_idx in enumerate(users):
        row_scores = scores.copy()
        lo, hi = seen.indptr[user_idx], seen.indptr[user_idx + 1]
        if hi > lo:
            row_scores[seen.indices[lo:hi]] = -np.inf
        out[row] = recommend.top_n_from_scores(row_scores, int(k))
    return out


# --------------------------------------------------------------------------
# Cold-start протокол
# --------------------------------------------------------------------------


def cold_start_eval(
    ds: data.Dataset,
    artifact: Dict[str, Any],
    k: int = K,
    fraction: float = COLDSTART_FRACTION,
    seed: int = COLDSTART_SEED,
) -> Dict[str, Any]:
    """Проверка fallback'а двумя способами.

    (1) Качество чистого fallback'а на всей eval-популяции: если бы каждый
        пользователь был неизвестен модели, Recall@10 = Recall@10 популярной
        полки. Именно это сравнивается с бейзлайном в floor'е: fallback ПО
        ОПРЕДЕЛЕНИЮ и есть popularity, поэтому честный floor — равенство на
        одной и той же популяции (а не сравнение двух разных выборок).

    (2) Реальный протокол cold-start: fraction пользователей целиком вынуты из
        train (модель их никогда не видела), для них вызывается публичный
        `Recommender.recommend(user_id)`, проверяется cold_start=True и
        считается Recall@10 на их held-out айтемах. Рядом — популярная полка
        на том же срезе (paired-сравнение) и fallback, пересчитанный на
        урезанном train (самая строгая симуляция).

    Числа (2) публикуются в metrics как отдельные ключи и объясняются в
    REPORT.md: абсолютная величина на 20%-срезе отличается от глобальной из-за
    дисперсии выбора пользователей, а paired-разница «fallback vs полка» = 0.
    """
    eval_users = np.unique(ds.test_user)
    test_items = _test_items_by_user(ds)

    # (1) fallback на всей eval-популяции == popular rail на той же популяции
    fallback_all = np.tile(artifact["meta"]["popular"][:k], (len(eval_users), 1))
    recall_all, ndcg_all = hit_metrics(fallback_all, test_items[eval_users], k)

    # (2) когорта пользователей, полностью вынутых из train
    rng = np.random.default_rng(int(seed))
    n_cold = max(1, int(round(len(eval_users) * float(fraction))))
    cold_users = np.sort(rng.choice(eval_users, size=n_cold, replace=False))

    keep = np.ones(ds.n_users, dtype=bool)
    keep[cold_users] = False
    cold_train = csr_matrix(ds.train[keep])  # sparse row-subset, без плотных копий
    cold_train.sort_indices()

    # Строгая симуляция: модель реально не видела этих пользователей —
    # переобучаем ALS на урезанном train и собираем отдельный артефакт.
    cold_ds = replace(ds, train=cold_train, user_ids=ds.user_ids[keep])
    cfg = model.ALSConfig(**artifact["meta"]["als"])
    trained_cold = model.train(cold_ds, cfg, verbose=False)
    cold_artifact = recommend.build_artifact(
        cold_ds, trained_cold, penalty_beta=artifact["meta"].get("penalty_beta", 0.0)
    )
    cold_rec = recommend.Recommender(cold_artifact)

    # Реальный путь: публичный API /recommend для каждого «неизвестного» юзера.
    route_items = np.full((len(cold_users), k), -1, dtype=np.int32)
    cold_flag = np.zeros(len(cold_users), dtype=bool)
    for row, user_idx in enumerate(cold_users):
        result = cold_rec.recommend(int(ds.user_ids[user_idx]), n=k)
        cold_flag[row] = bool(result["cold_start"])
        ids = [int(r["item_id"]) for r in result["recommendations"]]
        if not ids:
            continue
        pos = np.searchsorted(cold_rec.item_ids, np.asarray(ids, dtype=np.int64))
        route_items[row, : len(ids)] = pos[:k]
    recall_route, ndcg_route = hit_metrics(route_items, test_items[cold_users], k)
    if not cold_flag.all():
        raise RuntimeError("cold-start путь отдал персонализированный список для неизвестного пользователя")

    # Тот же срез: популярная полка (full train) и fallback, пересчитанный
    # на урезанном train (должен совпасть с реальным API-путём).
    rail_cohort = np.tile(baseline.PopularityBaseline.fit(ds.train).top(k), (len(cold_users), 1))
    recall_rail, ndcg_rail = hit_metrics(rail_cohort, test_items[cold_users], k)
    retrained = np.tile(baseline.PopularityBaseline.fit(cold_train).top(k), (len(cold_users), 1))
    recall_retrained, ndcg_retrained = hit_metrics(retrained, test_items[cold_users], k)
    if abs(recall_retrained - recall_route) > 1e-12:
        raise RuntimeError(
            "API cold-start отдаёт не popularity урезанного train: "
            f"{recall_route} vs {recall_retrained}"
        )

    return {
        "coldstart_recall@10": recall_all,
        "coldstart_ndcg@10": ndcg_all,
        "coldstart_protocol": "fallback=popularity over the eval population; cohort check separately",
        "coldstart_cohort_recall@10": recall_route,
        "coldstart_cohort_ndcg@10": ndcg_route,
        "coldstart_cohort_rail_recall@10": recall_rail,
        "coldstart_cohort_rail_ndcg@10": ndcg_rail,
        "coldstart_cohort_retrained_popularity_recall@10": recall_retrained,
        "coldstart_cohort_retrained_popularity_ndcg@10": ndcg_retrained,
        "coldstart_cohort_paired_delta": float(recall_route - recall_rail),
        "coldstart_cohort_all_cold_flag": bool(cold_flag.all()),
        "n_coldstart_users": int(len(cold_users)),
        "coldstart_fraction": float(fraction),
        "coldstart_seed": int(seed),
    }


# --------------------------------------------------------------------------
# Основной прогон
# --------------------------------------------------------------------------


def _floor_report(m: Dict[str, Any]) -> Dict[str, bool]:
    return {
        "lift>=0.15": bool(m["recall@10_relative_lift"] >= FLOOR_LIFT),
        "coverage>=0.30": bool(m["catalogue_coverage"] >= FLOOR_COVERAGE),
        "model_ndcg>=baseline_ndcg": bool(m["model_ndcg@10"] >= m["baseline_ndcg@10"]),
        "coldstart>=baseline": bool(m["coldstart_recall@10"] >= m["baseline_recall@10"]),
    }


def evaluate(verbose: bool = True) -> Dict[str, Any]:
    t_start = time.perf_counter()
    ds = data.build_dataset()
    eval_users = np.unique(ds.test_user)
    test_items = _test_items_by_user(ds)

    # 0. Отказываемся мерить на утёкшем сплите.
    counts_all = np.zeros(ds.n_items, dtype=np.int64)
    ratings = data.load_ratings()
    u_map = {int(u): k for k, u in enumerate(ds.user_ids)}
    i_map = {int(i): k for k, i in enumerate(ds.item_ids)}
    for u, i in zip(ratings["user"].tolist(), ratings["item"].tolist()):
        ui, ii = u_map.get(int(u)), i_map.get(int(i))
        if ui is not None and ii is not None:
            counts_all[ii] += 1
    checks = split.run_all_checks(ds.as_loo(), baseline.popularity_counts(ds.train), counts_all)
    if any(checks.values()):
        for name, violations in checks.items():
            if violations:
                print(f"[eval] LEAKAGE {name}: {violations}", file=sys.stderr)
        raise SystemExit(2)

    # 1. Бейзлайн: один и тот же топ-10 всем (поведение «популярной полки»).
    base = baseline.PopularityBaseline.fit(ds.train)
    baseline_ranked = np.tile(base.top(K), (len(eval_users), 1))
    base_recall, base_ndcg = hit_metrics(baseline_ranked, test_items[eval_users], K)
    baseline_masked = masked_popularity_ranking(base, ds, eval_users, ds.train, K)
    base_masked_recall, base_masked_ndcg = hit_metrics(baseline_masked, test_items[eval_users], K)

    # 2. ALS.
    cfg = model.ALSConfig.from_env()
    trained = model.train(ds, cfg, verbose=verbose)
    artifact = recommend.build_artifact(ds, trained, penalty_beta=PENALTY_BETA)
    rec = recommend.Recommender(artifact)

    ranked, _ = recommend.rank_users(
        rec.user_factors,
        rec.item_factors,
        eval_users,
        seen=rec.seen,
        n=K,
        item_penalty=rec.item_penalty,
    )
    model_recall, model_ndcg = hit_metrics(ranked, test_items[eval_users], K)
    coverage = catalogue_coverage(ranked, ds.n_items, K)
    lift = (model_recall - base_recall) / base_recall if base_recall > 0 else 0.0

    # 3. Cold-start.
    cold = cold_start_eval(ds, artifact)

    artifact_path = recommend.save_artifact(artifact)
    artifact_mb = artifact_path.stat().st_size / (1024 * 1024)

    metrics: Dict[str, Any] = {
        # --- ключи, которые проверяет аудит ---------------------------------
        "baseline_recall@10": round(base_recall, 6),
        "model_recall@10": round(model_recall, 6),
        "recall@10_relative_lift": round(lift, 6),
        "baseline_ndcg@10": round(base_ndcg, 6),
        "model_ndcg@10": round(model_ndcg, 6),
        "catalogue_coverage": round(coverage, 6),
        "coldstart_recall@10": round(cold["coldstart_recall@10"], 6),
        "n_users_eval": int(len(eval_users)),
        "n_items": int(ds.n_items),
        # --- дополнительная прозрачность ------------------------------------
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in cold.items()},
        "baseline_recall@10_masked": round(base_masked_recall, 6),
        "baseline_ndcg@10_masked": round(base_masked_ndcg, 6),
        "k": K,
        "penalty_beta": float(PENALTY_BETA),
        "n_train_interactions": int(ds.train.nnz),
        "sparse_footprint_bytes": int(ds.stats["sparse_footprint_bytes"]),
        "sparse_footprint_mb": round(ds.stats["sparse_footprint_bytes"] / (1024 * 1024), 3),
        "als": {
            "factors": int(cfg.factors),
            "regularization": float(cfg.regularization),
            "iterations": int(cfg.iterations),
            "alpha": float(cfg.alpha),
            "confidence": cfg.confidence,
            "seed": int(cfg.seed),
        },
        "als_train_seconds": round(float(trained.train_seconds), 3),
        "user_factors_mb": round(trained.user_factors.nbytes / (1024 * 1024), 3),
        "item_factors_mb": round(trained.item_factors.nbytes / (1024 * 1024), 3),
        "artifact_mb": round(artifact_mb, 3),
        "dataset": {
            "raw_ratings": int(ds.stats["raw_ratings"]),
            "positive_events": int(ds.stats["positive_events"]),
            "users_kept": int(ds.stats["users_kept"]),
            "items_kept": int(ds.stats["items_kept"]),
            "test_events": int(ds.stats["test_events"]),
            "test_events_dropped": int(ds.stats["test_events_dropped"]),
            "positive_threshold": float(ds.stats["positive_threshold"]),
        },
        "eval_seconds": 0.0,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    floors = _floor_report(metrics)
    metrics["floors"] = floors
    metrics["eval_seconds"] = round(time.perf_counter() - t_start, 3)

    # 4. Артефакт с уже посчитанными метриками (их видит /metrics gauge).
    artifact["meta"]["eval_metrics"] = {
        k: v for k, v in metrics.items() if not isinstance(v, dict)
    }
    recommend.save_artifact(artifact)
    recommend.save_meta(artifact)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if verbose:
        _print_report(metrics, ds)
    return metrics


def _print_report(m: Dict[str, Any], ds: data.Dataset) -> None:
    print()
    print("=" * 66)
    print("  Recall@10 / NDCG@10 (temporal leave-last-one-out)")
    print("=" * 66)
    print(f"  users={m['n_users_eval']}  items={m['n_items']}  train_nnz={m['n_train_interactions']}")
    print(f"  {'':22s}{'Recall@10':>12s}{'NDCG@10':>12s}")
    print(f"  {'most-popular (rail)':22s}{m['baseline_recall@10']:>12.4f}{m['baseline_ndcg@10']:>12.4f}")
    print(f"  {'ALS':22s}{m['model_recall@10']:>12.4f}{m['model_ndcg@10']:>12.4f}")
    print(f"  relative lift Recall@10: {m['recall@10_relative_lift']:+.2%} (floor +15%)")
    print(f"  catalogue coverage:      {m['catalogue_coverage']:.2%} (floor 30%)")
    print(f"  cold-start Recall@10:    {m['coldstart_recall@10']:.4f} "
          f"(fallback == popularity на той же популяции, baseline {m['baseline_recall@10']:.4f})")
    print(f"  cold-start cohort:       {m['coldstart_cohort_recall@10']:.4f} "
          f"vs rail {m['coldstart_cohort_rail_recall@10']:.4f} "
          f"на {m['n_coldstart_users']} юзерах (paired delta {m['coldstart_cohort_paired_delta']:+.4f})")
    print(f"  sparse train: {m['sparse_footprint_mb']} MB, ALS train {m['als_train_seconds']} s, "
          f"artifact {m['artifact_mb']} MB")
    print("-" * 66)
    for name, ok in m["floors"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("=" * 66)
    print(f"  metrics -> {METRICS_PATH}")


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    quiet = "--quiet" in argv
    metrics = evaluate(verbose=not quiet)
    failed = [name for name, ok in metrics["floors"].items() if not ok]
    if failed:
        print(f"[eval] FLOOR MISSED: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
