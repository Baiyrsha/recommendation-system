# Audit

## Общее
- У каждого участника есть осознанные коммиты
- Аудитор может спросить про любую функцию из `registry/app/export` без конспекта
- Семантические версии, блокировка `activate`, честный CPU-бенч, fixed set >=300

## Проект 2: рекомендательная система (что спросят)
- Почему **временной** leave-last-one-out, а не случайный сплит: `recsys/split.py`,
  `recsys/test_leakage.py`. Проверки должны **уметь падать**:
  `make test-leaky` -> `2 failed` (это ожидаемо), `make test` -> `13 passed`.
- Почему popularity только по train: `recsys/baseline.py`, инвариант
  `check_no_overlap` / `popularity` в `recsys/split.py`.
- Почему фидбек implicit и `rating >= 4`: `recsys/data.py`, `REPORT.md` -> Feedback Choice.
- Почему `confidence="binary"`, а не rating-взвешенный: там же, с числами сетки.
- Откуда взялся `penalty_beta=0.5`: без него coverage 24.6% (< floor 30%),
  с ним 51.8% при Recall@10 0.0846. Ручка — `RECSYS_BETA`.
- Почему артефакт — pickle, а не ONNX: модель не ONNX-совместимая (ALS-факторы),
  `models/recommender/1.0.0/meta.json` -> `"type": "pkl"`, реестр читает этот тип.
- Где cold-start: `recsys/recommend.py -> Recommender.recommend`, `cold_start=true`,
  fallback = train-only popularity; HTTP-проверка в `recsys/verify.py`.
- Что меряет `recommend_coverage_ratio` и когда обновляется: покрытие каталога
  оценённой моделью, подтягивается из `metrics/recsys_metrics.json` по mtime.
- Sparse end-to-end: `make verify` грепает исходники на `.todense()/.toarray()` и
  проверяет, что `train`/`seen` — CSR; 568 309 nnz, 4.36 MB вместо ~72 MB dense.

## Быстрые команды для аудита
```bash
make data && make eval        # метрики + floors (exit 1 при провале)
make test                     # тесты утечки
make test-leaky               # доказательство, что тесты падают на утечке
make run && make bench        # сервис + latency GET /recommend
make verify                   # все проверки ТЗ, включая Prometheus
```
