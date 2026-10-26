# -*- coding: utf-8 -*-
# Makefile — контракт аудита: make data && make eval (без Docker), затем build/run/bench.
#
# Рецепты намеренно не используют shell-специфичных команд (rm/curl/export):
# только `python -m ...` и `docker compose ...`. Поэтому файл одинаково работает
# в sh (macOS/Linux/Git Bash) и в cmd.exe на Windows, где GNU Make 3.81 не имеет sh.
#
# Python: если рядом есть .venv — берём его (Windows: .venv/Scripts/python.exe,
# POSIX: .venv/bin/python), иначе системный python.

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
SYS_PY  := python
else
VENV_PY := .venv/bin/python
SYS_PY  := python3
endif

PY := $(if $(wildcard $(VENV_PY)),$(VENV_PY),$(SYS_PY))

.PHONY: help data eval test test-leaky build run down logs bench verify clean \
        export-onnx quantize bench-vision

help:
	@echo "MovieLens-1M top-N recommender (recsys) + P1 serving platform"
	@echo ""
	@echo "  make data        скачать/распаковать MovieLens-1M в data/ (идемпотентно)"
	@echo "  make eval        собрать датасет, обучить ALS, посчитать метрики и floors"
	@echo "  make test        pytest: утечка + контракт /recommend (должно быть зелёным)"
	@echo "  make test-leaky  тот же набор с намеренно утёкшим сплитом (падает по дизайну)"
	@echo "  make build       docker compose build (linux/arm64)"
	@echo "  make run         docker compose up -d --build"
	@echo "  make down        docker compose down"
	@echo "  make logs        docker compose logs -f service"
	@echo "  make bench       latency GET /recommend -> metrics/bench_recommend.csv"
	@echo "  make verify      самопроверка по пунктам ТЗ"
	@echo "  make clean       down -v + удалить сгенерированные метрики/кэши"
	@echo ""
	@echo "  Используемый python: $(PY)"

# --- данные и качество -----------------------------------------------------

data:
	$(PY) -m recsys.data download

eval:
	$(PY) -m recsys.eval

test:
	$(PY) -m pytest recsys/test_leakage.py recsys/test_recommend.py -q

# Демонстрация, что тест умеет падать: RECSYS_LEAKY=random_loo -> 2 failed.
# Команда возвращает ненулевой код НАМЕРЕННО (см. REPORT.md).
test-leaky:
	$(PY) -c "import os,subprocess,sys; env=dict(os.environ, RECSYS_LEAKY='random_loo'); sys.exit(subprocess.call([sys.executable,'-m','pytest','recsys/test_leakage.py','-q'], env=env))"

# --- Docker ----------------------------------------------------------------

build:
	docker compose build

run:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f service

# --- измерения -------------------------------------------------------------

bench:
	$(PY) -m recsys.bench

verify:
	$(PY) -m recsys.verify

clean:
	-docker compose down -v
	$(PY) -m recsys.clean

# --- унаследовано от P1: экспорт vision-моделей (не участвует в recsys-пути) --

export-onnx:
	$(PY) serving/export/export_resnet50.py
	$(PY) serving/export/export_yolov8n.py

quantize:
	$(PY) serving/export/quantize_resnet_int8.py

bench-vision:
	$(PY) serving/export/download_benchset.py
	$(PY) serving/export/quantize_resnet_int8.py
	$(PY) serving/export/bench_resnet.py
