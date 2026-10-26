# -*- coding: utf-8 -*-
"""recsys/bench.py — latency бенч `GET /recommend` (контракт `make bench`).

Бенч идёт по HTTP против уже запущенного сервиса (`make run`), а не зовёт
Python-функцию напрямую: так в замер попадают сериализация JSON, ASGI-стек и
сеть, то есть ровно то, что видит клиент.

Профиль нагрузки:
  * warm  — реальные MovieLens user id из артефакта (персональный путь ALS);
  * cold  — заведомо неизвестные id (popularity fallback, не должен падать).

Соединение переиспользуется (keep-alive), иначе latency мерила бы TCP handshake.
Результат: metrics/bench_recommend.csv + сводка в stdout. Exit 1, если были
не-200 ответы или p95 хуже порога RECSYS_BENCH_P95_MS (по умолчанию 250 мс).
"""

from __future__ import annotations

import csv
import http.client
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import numpy as np

from recsys import recommend

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = Path(os.getenv("RECSYS_BENCH_CSV", str(ROOT / "metrics" / "bench_recommend.csv")))
BASE_URL = os.getenv("RECSYS_BENCH_URL", os.getenv("RECSYS_BASE_URL", "http://127.0.0.1:8000"))
WARM_REQUESTS = int(os.getenv("RECSYS_BENCH_REQUESTS", "200"))
COLD_REQUESTS = int(os.getenv("RECSYS_BENCH_COLD", "20"))
TOP_N = int(os.getenv("RECSYS_BENCH_N", "10"))
P95_LIMIT_MS = float(os.getenv("RECSYS_BENCH_P95_MS", "250"))
SEED = int(os.getenv("RECSYS_BENCH_SEED", "42"))


class _Client:
    """Минимальный keep-alive HTTP-клиент: один сокет на весь прогон."""

    def __init__(self, base_url: str):
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https"):
            raise SystemExit(f"[bench] неподдерживаемая схема URL: {base_url}")
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.https = parts.scheme == "https"
        self.conn = self._new_conn()

    def _new_conn(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=30)

    def get(self, path: str) -> Tuple[int, str, float]:
        t0 = time.perf_counter()
        try:
            self.conn.request("GET", path, headers={"Accept": "application/json"})
            resp = self.conn.getresponse()
            body = resp.read().decode("utf-8", "replace")
        except (http.client.HTTPException, OSError):
            # Один раз переоткрываем сокет (сервер мог закрыть keep-alive).
            self.conn.close()
            self.conn = self._new_conn()
            self.conn.request("GET", path, headers={"Accept": "application/json"})
            resp = self.conn.getresponse()
            body = resp.read().decode("utf-8", "replace")
        return int(resp.status), body, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _summary(rows: List[Dict[str, object]]) -> Dict[str, float]:
    lat = [float(r["latency_ms"]) for r in rows if int(r["status"]) == 200]
    if not lat:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "rps": 0.0}
    total_s = sum(lat) / 1000.0
    return {
        "n": len(lat),
        "mean": statistics.fmean(lat),
        "p50": _percentile(lat, 50),
        "p90": _percentile(lat, 90),
        "p95": _percentile(lat, 95),
        "p99": _percentile(lat, 99),
        "max": max(lat),
        "rps": len(lat) / total_s if total_s > 0 else 0.0,
    }


def _known_users() -> np.ndarray:
    """Реальные user id из артефакта; если артефакта нет — синтетические."""
    try:
        artifact = recommend.load_artifact()
        user_ids = np.asarray(artifact["user_ids"], dtype=np.int64)
    except Exception as exc:
        print(f"[bench] артефакт недоступен ({exc}); беру синтетические user id", file=sys.stderr)
        user_ids = np.arange(1, 6041, dtype=np.int64)
    rng = np.random.default_rng(SEED)
    n = max(1, min(WARM_REQUESTS, len(user_ids)))
    return np.sort(rng.choice(user_ids, size=n, replace=False))


def run() -> int:
    client = _Client(BASE_URL)
    rows: List[Dict[str, object]] = []

    status, body, _ = client.get("/health")
    if status != 200:
        print(f"[bench] /health -> {status}: сервис не поднят? ({BASE_URL})", file=sys.stderr)
        client.close()
        return 1

    # Прогрев: первый запрос тянет pickle/ленивую инициализацию, его в статистику не берём.
    for uid in (int(u) for u in _known_users()[: min(5, WARM_REQUESTS)]):
        client.get(f"/recommend?user_id={uid}&n={TOP_N}")

    cold_base = 10_000_000
    plan: List[Tuple[int, bool]] = [(int(uid), False) for uid in _known_users()]
    plan += [(cold_base + k, True) for k in range(COLD_REQUESTS)]

    for user_id, cold in plan:
        status, body, ms = client.get(f"/recommend?user_id={user_id}&n={TOP_N}")
        rows.append({
            "user_id": user_id,
            "cold_start": bool(cold),
            "n": TOP_N,
            "status": status,
            "latency_ms": round(ms, 3),
            "items": _n_items(body),
        })
    client.close()

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["user_id", "cold_start", "n", "status", "latency_ms", "items"])
        writer.writeheader()
        writer.writerows(rows)

    warm = _summary([r for r in rows if not r["cold_start"]])
    cold_s = _summary([r for r in rows if r["cold_start"]])
    overall = _summary(rows)
    bad = [r for r in rows if int(r["status"]) != 200 or int(r["items"]) <= 0]

    print()
    print("=" * 74)
    print(f"  GET /recommend latency  ({BASE_URL}, n={TOP_N})")
    print("=" * 74)
    header = f"  {'scenario':10s}{'n':>6s}{'mean':>10s}{'p50':>9s}{'p90':>9s}{'p95':>9s}{'p99':>9s}{'rps':>9s}"
    print(header)
    for name, s in (("warm (ALS)", warm), ("cold (pop)", cold_s), ("overall", overall)):
        print(
            f"  {name:10s}{s['n']:>6d}{s['mean']:>9.2f}ms{s['p50']:>8.2f}ms{s['p90']:>8.2f}ms"
            f"{s['p95']:>8.2f}ms{s['p99']:>8.2f}ms{s['rps']:>9.1f}"
        )
    print("-" * 74)
    print(f"  csv -> {CSV_PATH}")
    print("=" * 74)

    if bad:
        print(f"[bench] {len(bad)} запрос(ов) вернули не-200 или пустой список", file=sys.stderr)
        return 1
    if overall["p95"] > P95_LIMIT_MS:
        print(f"[bench] p95 {overall['p95']:.2f} ms > лимита {P95_LIMIT_MS:.0f} ms", file=sys.stderr)
        return 1
    return 0


def _n_items(body: str) -> int:
    try:
        payload = json.loads(body)
        return int(payload.get("n", len(payload.get("recommendations") or [])))
    except Exception:
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
