.PHONY: build run down logs eval bench clean export-onnx quantize bench-local

build:
	docker compose build

run:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f service

eval:
	@echo "==> /health"
	@curl -sf http://localhost:8000/health || (echo "FAIL /health" && exit 1)
	@echo "==> /models"
	@curl -sf http://localhost:8000/models || (echo "FAIL /models" && exit 1)
	@echo "==> /infer resnet50/1.0.0"
	@curl -sf -X POST http://localhost:8000/infer/resnet50/1.0.0 -F file=@samples/cat.jpg || (echo "FAIL /infer" && exit 1)
	@echo "==> OK eval"

export-onnx:
	python serving/export/export_resnet50.py
	python serving/export/export_yolov8n.py

quantize:
	python serving/export/quantize_resnet_int8.py

bench:
	python serving/export/download_benchset.py
	python serving/export/quantize_resnet_int8.py
	python serving/export/bench_resnet.py

bench-local: export-onnx bench

clean:
	docker compose down -v
	@rm -f metrics/benchmark.csv
	@echo "clean done"
