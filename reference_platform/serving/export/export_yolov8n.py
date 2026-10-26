# -*- coding: utf-8 -*-
# export_yolov8n.py
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "models" / "yolov8n" / "1.0.0"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ONNX_PATH = OUT_DIR / "model.onnx"

def main():
    print(f"[export_yolov8n] -> {ONNX_PATH}")
    try:
        model = YOLO("yolov8n.pt")
    except Exception:
        model = YOLO("yolov8n.pt")
    model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
    src = Path("yolov8n.onnx")
    if src.exists():
        src.replace(ONNX_PATH)
    print("[export_yolov8n] done")

if __name__ == "__main__":
    main()
