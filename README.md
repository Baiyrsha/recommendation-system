# mldevops-foundations

Единая платформа **serving + мониторинг** CV-моделей под **linux/arm64** (Apple Silicon):
FastAPI + ONNX Runtime, семантический registry с runtime-switch, статическая int8-квантизация + честный бенч, Prometheus + Grafana, CI и `reference_platform/`.

Это первый и «задающий планку» проект ветки: каркас, в который деплоятся все последующие модели.

## Возможности

- Два типа моделей за одним сервисом: **ResNet50** (классификатор) и **YOLOv8n** (детектор).
- Семантический реестр `models/<name>/<version>/` + переключение активной версии в рантайме без рестарта.
- Статическая int8 (QDQ) квантизация с калибровкой и бенчем fp32/int8 на одном CPU EP.
- Мониторинг Prometheus + Grafana (latency / throughput / errors) на linux/arm64.
- `reference_platform/` — золотая копия каркаса, которую форкают следующие проекты.

## Эндпоинты

| Метод | Путь | Описание |
|-------|------|----------|
| GET  | `/health` | `{"status":"ok"}` |
| GET  | `/models` | список `{name, version, type, active}` (3 модели) |
| POST | `/infer/{name}/{version}` | предсказание по конкретной версии (класс+скор / боксы) |
| GET  | `/metrics` | метрики Prometheus |
| POST | `/models/activate/{name}/{version}` | переключить активную версию в рантайме |

## Быстрый старт

```bash
git clone <repo-url> && cd mldevops-foundations
python3 -m venv .env
source .env/bin/activate
# 1) Зависимости для экспорта моделей (torch/ultralytics — только локально, не в контейнер)
pip install -r requirements-export.txt

# 2) Подготовить фиксированный набор изображений (>=300 реальных фото) и экспортировать модели
python3 serving/export/download_benchset.py
python3 serving/export/export_resnet50.py      # fp32 -> models/resnet50/1.0.0/
python3 serving/export/export_yolov8n.py       # -> models/yolov8n/1.0.0/
python3 serving/export/quantize_resnet_int8.py # int8 -> models/resnet50/1.1.0-int8/

# 3) Поднять стек (service + Prometheus + Grafana), платформа linux/arm64
make run && sleep 30

# 4) Проверка
curl http://localhost:8000/health
curl http://localhost:8000/models
```

Сервис: http://localhost:8000 (Swagger: `/docs`) · 
http://localhost:8000/models
http://localhost:8000/metrics
http://localhost:8000/docs
Prometheus: http://localhost:9090 · Grafana: http://localhost:3000 (admin/admin)

## Makefile

```text
make build       # docker compose build (linux/arm64)
make run         # docker compose up -d --build
make down        # docker compose down
make logs        # логи сервиса
make eval        # прогон эндпоинтов (health/models/infer), exit != 0 при сбое
make bench       # download + квантизация + бенч -> metrics/benchmark.csv
make clean       # down -v + удалить benchmark.csv
```

## Квантизация и бенч

`make bench` сравнивает fp32 (1.0.0) и int8 static QDQ (1.1.0-int8) строго на `CPUExecutionProvider`, на фиксированном наборе ≥300 изображений, и пишет `metrics/benchmark.csv`.

Floor: `(int8 p50 ≤ 70% fp32 p50) ИЛИ (int8 size ≤ 55% fp32 size)` **И** `accuracy drop ≤ 2%` (top-5). Подробные цифры и обоснование — в `REPORT.md`.

## Мониторинг

Prometheus скрапит `service:8000/metrics`; Grafana-дашборд (`monitoring/grafana-dashboard.json`) показывает latency p50/p95, throughput и error-rate. Datasource provisioning подключает Prometheus автоматически.

## Registry

`serving/registry.py` сканирует `models/<name>/<version>/`, читает `meta.json`, грузит ONNX-сессии (CPU EP) и хранит активную версию под `threading.RLock`. `GET /models` и `POST /models/activate/...` работают поверх реальных загруженных моделей.

## reference_platform/

Золотая копия каркаса: те же эндпоинты, registry, мониторинг, Makefile и `docker-compose.yml` с `platform: linux/arm64`. `docker compose up` изнутри `reference_platform/` поднимает service + Prometheus + Grafana — именно этот скелет форкают следующие проекты.

## Структура репозитория

```text
mldevops-foundations/
├── Makefile                       # build | run | down | logs | eval | bench | clean
├── docker-compose.yml             # service + prometheus(9090) + grafana(3000), platform: linux/arm64
├── Dockerfile
├── requirements.txt               # runtime контейнера (без torch)
├── requirements-export.txt        # torch/ultralytics для локального экспорта
├── README.md
├── REPORT.md                      # What I Built / Quantization / Monitoring / Weak / 16GB
├── serving/
│   ├── app.py                     # FastAPI: все каноничные эндпоинты + Prometheus
│   ├── registry.py                # семантический реестр + runtime switch
│   └── export/                    # экспорт resnet50/yolov8n, int8-квантизация, бенч
├── models/
│   ├── resnet50/1.0.0/            # fp32 baseline (model.onnx + meta.json)
│   ├── resnet50/1.1.0-int8/       # int8 static QDQ
│   └── yolov8n/1.0.0/             # детектор
├── monitoring/                    # prometheus.yml, grafana-dashboard.json, datasource provisioning
├── metrics/benchmark.csv          # артефакт make bench
├── samples/                       # >=300 изображений для бенча + cat.jpg для демо
├── .github/workflows/ci.yml       # сборка arm64-образа
└── reference_platform/            # GOLDEN COPY каркаса
```

## Аудит

См. `audit/README.md`: каждый участник должен уметь объяснить без конспекта любую задетую функцию (registry/app/export). Ключевые места: семантические версии, блокировка `activate`, честный CPU-бенч на фиксированном наборе.
