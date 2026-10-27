# Аудитору
Проект построен на базе превого проекта. grafana и prometheus на текущем этапе никакого значения и ценности не имеет - это проверялось в первом проекте.
На этом этапе нужно убедиться, что ссылки вида http://localhost:8000/recommend?user_id=987654320&n=7 работают и действительно выдают разные рекомендации в зависимости от user_id. Все остальное либо из старого задания, либо типовые требования из задания. Предварительная подготовка данных и обучение требует доплнительных шагов и времени, это указано далее в README.md

# MovieLens-1M top-N recommender на платформе P1

Второй проект курса: рекомендательная система, которая отдаёт персонализированный
top-10 через **ту же самую платформу serving+mониторинга**, что и первый проект
(FastAPI + ONNX Runtime registry + Prometheus + Grafana, `linux/arm64`).
P1-эндпоинты и артефакты ResNet50/YOLOv8n сохранены как есть; к ним добавлен
ровно один новый роут — `GET /recommend`.

Главный вопрос проекта: **бьёт ли персонализация «популярную полку»** — тот самый
rail «Most Popular This Week», который продукт часто выдаёт за рекомендации.
Ответ измерен, а не заявлен: **Recall@10 вырос с 0.0250 до 0.0846 (+238%)** при
покрытии каталога 51.8% (floor — 30%).

Полный отчёт с числами, выбором фидбека и слабыми местами — [`REPORT.md`](REPORT.md).
Материалы первого проекта — [`docs/README-project1.md`](docs/README-project1.md),
[`docs/REPORT-project1.md`](docs/REPORT-project1.md).

## Результаты (temporal leave-last-one-out, 5991 пользователь)

| Метрика | Most-popular baseline | ALS (этот проект) | Floor |
|---|---|---|---|
| Recall@10 | 0.0250 | **0.0846** | lift ≥ +15% |
| Относительный lift Recall@10 | — | **+238.0%** | ≥ +15% |
| NDCG@10 | 0.0122 | **0.0411** | ≥ baseline |
| Catalogue coverage (top-10 всех юзеров) | 0.32% (10 айтемов) | **51.8%** | ≥ 30% |
| Cold-start Recall@10 (fallback) | 0.0250 | **0.0250** | ≥ baseline |
| Cold-start cohort (20% юзеров вынуты, ALS переобучен) | 0.0159 (rail) | **0.0192** | — |

Дополнительно: ALS обучается **0.6–0.9 с** на CPU, train-матрица занимает **4.36 MB**
при nnz = 568 309, артефакт модели — **6.8 MB**, задержка `GET /recommend`
локально — **p50 1.95 мс / p95 3.07 мс** (220 запросов, keep-alive), в контейнере
`linux/arm64` под QEMU — **p50 24 мс / p95 46–51 мс**; весь стек из трёх
контейнеров — **527 MiB** RSS.

## Как это устроено

```
recsys/
  data.py          MovieLens-1M -> scipy.sparse.csr_matrix (никогда не плотная)
  split.py         temporal leave-last-one-out + проверки утечки
  baseline.py      most-popular baseline (popularity строго по train)
  model.py         implicit ALS на CPU (factors=64, reg=0.05, iter=20)
  recommend.py     top-N, popularity-penalty, cold-start fallback, артефакт
  eval.py          метрики + floors -> metrics/recsys_metrics.json (make eval)
  test_leakage.py  9 тестов, которые умеют падать (RECSYS_LEAKY=...)
  test_recommend.py контракт /recommend: n, без seen, cold-start, pkl-мета
  bench.py         latency GET /recommend -> metrics/bench_recommend.csv
  verify.py        самопроверка по пунктам ТЗ (make verify)
  clean.py         удаление сгенерированных артефактов (make clean)
serving/
  app.py           P1-роуты + GET /recommend + recsys-метрики
  registry.py      реестр моделей: model.onnx ИЛИ model.pkl по meta.json["type"]
models/
  recommender/1.0.0/{model.pkl, meta.json}   артефакт recsys (type: pkl)
  resnet50/, yolov8n/                        P1-модели (не тронуты)
metrics/recsys_metrics.json                  результат make eval
```

### Данные и сплит

* MovieLens-1M, **не** 25M. Скачивается `make data` (5.9 MB), в git не хранится.
* Фидбек implicit: позитив = `rating >= 4` (575 281 из 1 000 209 событий).
* Каталог и пользователи фильтруются по числу train-взаимодействий (≥ 5),
  итеративно до неподвижной точки: 6038 → 6027 пользователей, 3533 → 3117 айтемов.
  Тест в фильтрации не участвует.
* Сплит: у каждого пользователя **последнее по timestamp** взаимодействие уходит
  в test, остальное — в train. Ровно один held-out на пользователя, поэтому
  Recall@10 == HitRate@10, а NDCG@10 = mean(1/log2(rank+1)) при попадании в top-10.
* Popularity для бейзлайна и для cold-start считается **только по train**.

### Модель

implicit ALS (CPU), `factors=64`, `regularization=0.05`, `iterations=20`,
`confidence="binary"`, `seed=42`. Поверх ALS — переранжирование
`score / (popularity + 1)^0.5`: без него модель залипает на хитах и покрытие
каталога падает до 24.6% (ниже floor), с ним — 51.8% при том же Recall.

Сервинг **не требует implicit**: артефакт — обычный pickle со словарём
numpy/scipy-объектов (факторы, id-мапы, заголовки, train-only popularity, CSR
«уже виденного», штраф за популярность). Поэтому контейнер остаётся лёгким, а
обучение живёт отдельно от инференса.

**Cold-start.** Неизвестный `user_id` не даёт 500 и не даёт пустой список:
возвращается тот же популярный top-10 (`cold_start=true`, `fallback=popularity`).
Это проверяется и модульно, и по HTTP.

## Быстрый старт

Нужны Docker Desktop (linux/arm64 через QEMU на x86) и Python 3.10+.

```bash
# 1) окружение для обучения (host, без Docker)
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-train.txt

# 2) данные, обучение, метрики, floors (exit != 0 при провале floor)
make data
make eval
make test          # 13 тестов: 9 на утечку + 4 на контракт /recommend

# 3) сервис и мониторинг
make run           # FastAPI :8000, Prometheus :9090, Grafana :3000
make bench         # latency GET /recommend -> metrics/bench_recommend.csv
make verify        # самопроверка по пунктам ТЗ
```

Windows без `make`: `winget install --id GnuWin32.Make`, затем `make` работает из
PowerShell/cmd. Рецепты Makefile не используют `rm`/`export`/heredoc, поэтому
одинаково идут в `sh` и в `cmd.exe`.

## API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | `{"status":"ok"}` (P1) |
| GET | `/models` | список моделей `{name, version, type, active}` (P1; теперь видит и `recommender/1.0.0` с `type: "pkl"`) |
| POST | `/infer/{name}/{version}` | инференс изображений (P1); для pkl-модели честный `415` |
| GET | `/metrics` | Prometheus exposition (P1 + recsys-метрики) |
| POST | `/models/activate/{name}/{version}` | runtime-switch активной версии (P1) |
| **GET** | **`/recommend?user_id=<id>&n=10`** | **новый: top-N рекомендации** |

```bash
curl "http://localhost:8000/recommend?user_id=1&n=5"
```

```json
{
  "user_id": 1,
  "cold_start": false,
  "fallback": "als",
  "n": 5,
  "recommendations": [
    {"rank": 1, "item_id": 364, "title": "Lion King, The (1994)", "score": 0.024319},
    {"rank": 2, "item_id": 2687, "title": "Tarzan (1999)", "score": 0.017333},
    {"rank": 3, "item_id": 2081, "title": "Little Mermaid, The (1989)", "score": 0.017095}
  ],
  "model": "recommender/1.0.0"
}
```

В выдаче нет айтемов, с которыми пользователь уже взаимодействовал в train
(проверяется в `make verify` и в `recsys/verify.py`).

P1-путь с картинками не тронут: `/infer/{name}/{version}` работает как раньше,
но веса ResNet50/YOLOv8n в git не лежат (`*.onnx` в `.gitignore`) — они
появляются после `make export-onnx` (нужен `requirements-export.txt`). Для
recsys-сценария vision-веса не нужны; `/models` в чистом клоне показывает только
`recommender/1.0.0` (type `pkl`).

## Мониторинг

Сервис экспортирует (помимо P1-метрик):

* `recommend_requests_total{status,cold_start}` — счётчик запросов `/recommend`;
* `recommend_coverage_ratio` — покрытие каталога оценённой моделью (обновляется
  из `metrics/recsys_metrics.json` по mtime, т.е. после каждого `make eval`);
* `recommend_latency_seconds{cold_start}` — гистограмма задержек;
* `recommend_items_served_total` — число выданных item-слотов.

Prometheus-конфиг уже скрейпит `service:8000`, цель UP проверяется в
`make verify` (вместе с запросами `recommend_requests_total` и
`recommend_coverage_ratio`). Grafana-дашборд дополнен панелями recsys.

## Проверки

```bash
make test        # честный сплит + контракт сервинга: 13 passed
make test-leaky  # намеренно утёкший сплит: падает (2 failed) — доказательство, что тест не фиктивен
make verify      # 14 структурных/сервисных проверок по пунктам ТЗ
```

`RECSYS_LEAKY=random_loo python -m pytest recsys/test_leakage.py -q` — то же,
что `make test-leaky`: `test_held_out_is_in_future` и агрегированная проверка
обязаны покраснеть на перемешанном сплите.

## Ограничения и решения

* Только sparse: `train`/`seen` — `csr_matrix`, плотная user×item матрица не
  создаётся нигде (в `make verify` есть статическая проверка на `.todense()`).
* 16 GB RAM хватает с большим запасом: обучение — секунды, сервис — десятки MB.
  Точные замеры в разделе «Hardware constraints (16 GB)» в `REPORT.md`.
* Каталог после фильтра — 3117 айтемов из 3533; это осознанный компромисс,
  чтобы у каждого айтема было достаточно сигнала.
* Recall@10 под LLOO — шумная метрика (один релевантный айтем на пользователя),
  поэтому рядом считаются NDCG@10 и coverage, а не только Recall.

# Авторы
* Abay Chilikbayev #achilikb
* Әсет Байырша #abaiyrsh
* Assel Kuketayeva #akuketay
