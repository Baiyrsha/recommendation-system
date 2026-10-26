# -*- coding: utf-8 -*-
"""recsys/verify.py — самопроверка проекта по пунктам аудита (`make verify`).

Проверки делятся на три группы:

  A. Структурные (без сети): разреженность, сплит, train-only popularity,
     артефакт, регистрация pkl, набор роутов, отсутствие MovieLens-25M.
  B. Метрики: metrics/recsys_metrics.json содержит контрактные ключи и все
     floor'ы пройдены.
  C. Сервис (если поднят): GET /recommend отдаёт 200 и не показывает
     уже виденное, неизвестный user_id не падает, Prometheus видит цель UP и
     обе recsys-метрики.

Каждый пункт печатается как PASS/FAIL/SKIP. Exit 1, если есть хотя бы один FAIL.
HTTP-часть пропускается (SKIP), если сервис не поднят — `make verify` не должен
требовать запущенного Docker, но `make run && make verify` проверяет всё.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from scipy.sparse import csr_matrix, issparse

from recsys import baseline, data, recommend, split

ROOT = Path(__file__).resolve().parents[1]
SERVING_URL = os.getenv("RECSYS_BASE_URL", "http://127.0.0.1:8000")
PROM_URL = os.getenv("RECSYS_PROM_URL", "http://127.0.0.1:9090")
METRICS_PATH = Path(os.getenv("RECSYS_METRICS_PATH", str(ROOT / "metrics" / "recsys_metrics.json")))
HTTP_TIMEOUT = float(os.getenv("RECSYS_VERIFY_TIMEOUT", "5"))

REQUIRED_ROUTES = {
    "/health",
    "/models",
    "/models/activate/{name}/{version}",
    "/metrics",
    "/infer/{name}/{version}",
    "/recommend",
}
CONTRACT_KEYS = (
    "baseline_recall@10",
    "model_recall@10",
    "recall@10_relative_lift",
    "baseline_ndcg@10",
    "model_ndcg@10",
    "catalogue_coverage",
    "coldstart_recall@10",
)
FORBIDDEN_PATTERNS = (
    (r"\.todense\(", "плотная копия матрицы (.todense)"),
    (r"\.toarray\(", "плотная копия матрицы (.toarray)"),
    (r"ml-25m", "MovieLens-25M"),
    (r"ml_25m", "MovieLens-25M"),
)


@dataclass
class Result:
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str = ""


@dataclass
class Report:
    results: List[Result] = field(default_factory=list)

    def add(self, name: str, ok: Optional[bool], detail: str = "") -> None:
        status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        self.results.append(Result(name, status, detail))

    def check(self, name: str, problems: List[str], detail_ok: str = "") -> None:
        self.add(name, not problems, "; ".join(problems) if problems else detail_ok)

    @property
    def failed(self) -> List[Result]:
        return [r for r in self.results if r.status == "FAIL"]

    def render(self) -> str:
        width = max(len(r.name) for r in self.results) if self.results else 10
        lines = ["", "=" * 78, "  Проверка соответствия ТЗ", "=" * 78]
        for r in self.results:
            lines.append(f"  {r.status:4s}  {r.name:<{width}s}  {r.detail}")
        lines.append("-" * 78)
        passed = sum(1 for r in self.results if r.status == "PASS")
        skipped = sum(1 for r in self.results if r.status == "SKIP")
        lines.append(f"  PASS={passed}  FAIL={len(self.failed)}  SKIP={skipped}")
        lines.append("=" * 78)
        return "\n".join(lines)


# --------------------------------------------------------------------------
# A. Структурные проверки
# --------------------------------------------------------------------------


def check_sources(report: Report) -> None:
    """Разреженность и «никакого 25M»: статический обход исходников."""
    problems: List[str] = []
    for rel in sorted((ROOT / "recsys").glob("*.py")):
        if rel.name == "verify.py":
            continue  # здесь сами паттерны и живут
        text = rel.read_text(encoding="utf-8")
        for pattern, label in FORBIDDEN_PATTERNS:
            if re.search(pattern, text):
                problems.append(f"{rel.name}: {label}")
    for rel in sorted((ROOT / "serving").glob("**/*.py")):
        if "export" in rel.parts:
            continue
        text = rel.read_text(encoding="utf-8")
        for pattern, label in FORBIDDEN_PATTERNS:
            if re.search(pattern, text):
                problems.append(f"{rel.relative_to(ROOT)}: {label}")
    report.check("sources: sparse only / no MovieLens-25M", problems, "recsys+serving чисты")


def check_dataset(report: Report) -> Optional[data.Dataset]:
    """Сплит, train-only popularity и разреженность собранного датасета."""
    if not (data.raw_dir() / "ratings.dat").exists():
        report.add("dataset: temporal leave-last-one-out", None, "нет data/ — `make data`")
        report.add("dataset: popularity train-only", None, "нет data/")
        report.add("dataset: sparse matrix", None, "нет data/")
        return None

    ds = data.build_dataset()
    user, item, _ = ds.train_coo()

    # Доли секунды: полный таймлайн нужен только для проверки инварианта popularity.
    ratings = data.load_ratings()
    u_map = {int(u): k for k, u in enumerate(ds.user_ids)}
    i_map = {int(i): k for k, i in enumerate(ds.item_ids)}
    counts_all = np.bincount(
        [i_map[int(i)] for i in ratings["item"].tolist() if int(i) in i_map],
        minlength=ds.n_items,
    ).astype(np.int64)

    checks = split.run_all_checks(ds.as_loo(), baseline.popularity_counts(ds.train), counts_all)
    split_problems = [f"{k}: {v}" for k, v in checks.items() if v]
    report.check(
        "dataset: temporal leave-last-one-out",
        split_problems,
        f"{len(ds.test_user)} held-out, по одному на пользователя",
    )

    pop_problems = list(checks.get("popularity_train_only", []))
    if not np.array_equal(baseline.popularity_counts(ds.train), np.bincount(ds.train.indices, minlength=ds.n_items)):
        pop_problems.append("popularity != bincount(train)")
    report.check(
        "dataset: popularity train-only",
        pop_problems,
        f"counts_train <= counts_all, {int((counts_all > 0).sum())} айтемов в каталоге",
    )

    dense_bytes = int(ds.n_users) * int(ds.n_items) * 4
    sparse_ok = (
        issparse(ds.train)
        and isinstance(ds.train, csr_matrix)
        and ds.train.format == "csr"
    )
    footprint = split.sparse_footprint(ds.train)
    report.check(
        "dataset: sparse matrix",
        [] if sparse_ok else ["train не csr_matrix"],
        f"{ds.train.shape[0]}x{ds.train.shape[1]} nnz={ds.train.nnz} "
        f"{footprint / 2**20:.2f} MB (dense было бы {dense_bytes / 2**20:.0f} MB)",
    )
    return ds


def check_routes(report: Report) -> None:
    app_py = ROOT / "serving" / "app.py"
    text = app_py.read_text(encoding="utf-8")
    routes = {
        m.group(1)
        for m in re.finditer(r"@app\.(?:get|post|put|delete)\(\s*[\"']([^\"']+)[\"']", text)
    }
    missing = REQUIRED_ROUTES - routes
    extra = routes - REQUIRED_ROUTES
    problems = []
    if missing:
        problems.append(f"нет роутов P1/recsys: {sorted(missing)}")
    if extra:
        problems.append(f"лишние роуты: {sorted(extra)}")
    report.check(
        "serving: P1 endpoints untouched, +GET /recommend",
        problems,
        f"{len(routes)} роутов: {', '.join(sorted(routes))}",
    )


def check_artifact(report: Report, ds: Optional[data.Dataset]) -> Optional[recommend.Recommender]:
    path = recommend.default_artifact_path()
    meta_path = recommend.default_meta_path(path)
    if not path.exists():
        report.add("artifact: model.pkl", False, f"нет {path} — выполните `make eval`")
        report.add("artifact: meta.json / registered as pkl", False, "нет весов")
        return None
    report.add("artifact: model.pkl", True, f"{path.stat().st_size / 2**20:.2f} MB")

    problems: List[str] = []
    card: Dict[str, Any] = {}
    if not meta_path.exists():
        problems.append(f"нет {meta_path.name}")
    else:
        card = json.loads(meta_path.read_text(encoding="utf-8"))
        for key, expected in (
            ("type", "pkl"),
            ("framework", "implicit"),
            ("task", "ranking"),
            ("metric", "recall@10"),
        ):
            if card.get(key) != expected:
                problems.append(f"meta.{key}={card.get(key)!r}, ожидалось {expected!r}")
    report.check("artifact: meta.json / registered as pkl", problems, f"type=pkl, framework=implicit, task=ranking")

    artifact = recommend.load_artifact(path)
    rec = recommend.Recommender(artifact)
    problems = []
    seen = artifact.get("seen")
    if not isinstance(seen, csr_matrix):
        problems.append("seen не csr_matrix")
    else:
        if seen.format != "csr":
            problems.append("seen не в CSR-формате")
        if ds is not None and seen.nnz != ds.train.nnz:
            problems.append("seen.nnz != train.nnz")
    if rec.user_factors.shape[1] != rec.item_factors.shape[1]:
        problems.append("размерность факторов не совпадает")
    if rec.user_factors.dtype != np.float32:
        problems.append(f"user_factors dtype={rec.user_factors.dtype}")
    report.check(
        "artifact: only numpy/scipy payload (no implicit needed)",
        problems,
        f"factors {rec.user_factors.shape} + seen csr {artifact['seen'].shape}",
    )
    return rec


def check_contract(report: Report) -> None:
    if not METRICS_PATH.exists():
        report.add("metrics: contract keys + floors", False, f"нет {METRICS_PATH} — `make eval`")
        return
    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    missing = [k for k in CONTRACT_KEYS if k not in payload]
    problems = [f"нет ключа {k}" for k in missing]
    floors = payload.get("floors") or {}
    for name, ok in floors.items():
        if not ok:
            problems.append(f"floor не пройден: {name}")
    if not floors:
        problems.append("нет блока floors")
    detail = (
        f"lift={payload.get('recall@10_relative_lift'):.2%} "
        f"coverage={payload.get('catalogue_coverage'):.2%} "
        f"ndcg {payload.get('baseline_ndcg@10'):.4f}->{payload.get('model_ndcg@10'):.4f} "
        f"cold={payload.get('coldstart_recall@10'):.4f}"
        if not missing
        else ""
    )
    report.check("metrics: contract keys + floors", problems, detail)


# --------------------------------------------------------------------------
# C. Проверки сервиса (если он поднят)
# --------------------------------------------------------------------------


def _http_json(url: str) -> Tuple[int, Any]:
    try:
        with urlopen(url, timeout=HTTP_TIMEOUT) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except URLError as exc:
        raise ConnectionError(str(exc)) from exc


def _http_text(url: str) -> Tuple[int, str]:
    try:
        with urlopen(url, timeout=HTTP_TIMEOUT) as resp:
            return int(resp.status), resp.read().decode("utf-8", "replace")
    except URLError as exc:
        raise ConnectionError(str(exc)) from exc


def check_service(report: Report, rec: Optional[recommend.Recommender], prometheus: bool = True) -> None:
    try:
        status, _ = _http_json(f"{SERVING_URL}/health")
    except Exception as exc:
        report.add("service: GET /recommend (warm)", None, f"сервис не поднят ({exc.__class__.__name__})")
        report.add("service: unknown user_id -> popularity, no 500", None, "сервис не поднят")
        report.add("service: recsys metrics exposed", None, "сервис не поднят")
        report.add("prometheus: target UP", None, "сервис не поднят")
        report.add("prometheus: recsys metrics queryable", None, "сервис не поднят")
        return

    uid = int(rec.user_ids[0]) if rec is not None else 1
    try:
        status, payload = _http_json(f"{SERVING_URL}/recommend?{urlencode({'user_id': uid, 'n': 10})}")
        items = payload.get("recommendations") or []
        problems = []
        if status != 200:
            problems.append(f"HTTP {status}")
        if len(items) != 10:
            problems.append(f"n={len(items)} вместо 10")
        if payload.get("cold_start"):
            problems.append("известный пользователь помечен как cold_start")
        cold = 0
        for row in items:
            pos = int(np.searchsorted(rec.item_ids, int(row["item_id"])))
            if pos < len(rec.item_ids) and int(rec.item_ids[pos]) == int(row["item_id"]):
                lo, hi = rec.seen.indptr[0], rec.seen.indptr[1]
                if pos in rec.seen.indices[lo:hi]:
                    cold += 1
        if cold:
            problems.append(f"{cold} уже виденных айтемов в выдаче")
        report.check("service: GET /recommend (warm)", problems, f"user_id={uid}, top-10, без seen")
    except Exception as exc:
        report.add("service: GET /recommend (warm)", False, f"{exc.__class__.__name__}: {exc}")

    try:
        status, payload = _http_json(f"{SERVING_URL}/recommend?{urlencode({'user_id': 987654321, 'n': 10})}")
        items = payload.get("recommendations") or []
        problems = []
        if status != 200:
            problems.append(f"HTTP {status}")
        if len(items) != 10:
            problems.append(f"n={len(items)}")
        if not payload.get("cold_start"):
            problems.append("cold_start=false для неизвестного id")
        if payload.get("fallback") != "popularity":
            problems.append(f"fallback={payload.get('fallback')!r}")
        report.check(
            "service: unknown user_id -> popularity, no 500",
            problems,
            "200, cold_start=true, fallback=popularity",
        )
    except Exception as exc:
        report.add("service: unknown user_id -> popularity, no 500", False, f"{exc.__class__.__name__}: {exc}")

    try:
        _, text = _http_text(f"{SERVING_URL}/metrics")
        has_req = "recommend_requests_total" in text
        has_cov = "recommend_coverage_ratio" in text
        report.check(
            "service: recsys metrics exposed",
            [] if (has_req and has_cov) else [f"recommend_requests_total={has_req}, recommend_coverage_ratio={has_cov}"],
            "recommend_requests_total + recommend_coverage_ratio",
        )
    except Exception as exc:
        report.add("service: recsys metrics exposed", False, f"{exc.__class__.__name__}: {exc}")

    if not prometheus:
        report.add("prometheus: target UP", None, "отключено")
        report.add("prometheus: recsys metrics queryable", None, "отключено")
        return

    try:
        status, targets = _http_json(f"{PROM_URL}/api/v1/targets")
        active = (targets.get("data") or {}).get("activeTargets") or []
        up = [t for t in active if str(t.get("health", "")).lower() == "up"]
        problems = [] if up else [f"{len(active)} целей, ни одна не UP"]
        report.check(
            "prometheus: target UP",
            problems,
            "; ".join(f"{t['labels'].get('job')}={t['health']}" for t in active) or "нет целей",
        )
    except Exception as exc:
        report.add("prometheus: target UP", None, f"{PROM_URL} недоступен ({exc.__class__.__name__})")

    try:
        query_problems = []
        for name in ("recommend_requests_total", "recommend_coverage_ratio"):
            _, body = _http_json(f"{PROM_URL}/api/v1/query?{urlencode({'query': name})}")
            result = (body.get("data") or {}).get("result") or []
            if not result:
                query_problems.append(f"{name}: пустой результат")
        report.check(
            "prometheus: recsys metrics queryable",
            query_problems,
            "recommend_requests_total + recommend_coverage_ratio возвращают серии",
        )
    except Exception as exc:
        report.add("prometheus: recsys metrics queryable", None, f"{PROM_URL} недоступен ({exc.__class__.__name__})")


# --------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    report = Report()
    check_sources(report)
    check_routes(report)
    ds = check_dataset(report)
    rec = check_artifact(report, ds)
    check_contract(report)
    check_service(report, rec, prometheus=os.getenv("RECSYS_VERIFY_PROM", "1") != "0")
    print(report.render())
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
