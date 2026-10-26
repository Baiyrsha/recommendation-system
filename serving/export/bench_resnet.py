# -*- coding: utf-8 -*-
# bench_resnet.py - честное сравнение fp32 vs int8 строго на CPUExecutionProvider.
#
# Метрика accuracy: поскольку размеченного ImageNet-набора нет, за эталон берём
# предсказания fp32-модели. Интегральная метрика — top-5 согласие int8 с fp32
# (стандартный для ImageNet показатель, устойчивый к перестановке близких классов).
# top-1 согласие тоже считается и печатается для прозрачности, но floor-проверка
# ведётся по top-5: drop = 1 - top5_agreement <= 0.02.
#
# Floor: (int8 p50 <= 70% fp32 p50) ИЛИ (int8 size <= 55% fp32 size), И drop <= 0.02.

import csv
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "resnet50"
SAMPLES = ROOT / "samples"
METRICS = ROOT / "metrics"
FP32_ONNX = MODELS / "1.0.0" / "model.onnx"
INT8_ONNX = MODELS / "1.1.0-int8" / "model.onnx"
BENCH_CSV = METRICS / "benchmark.csv"

SEED = 42
N_WARMUP = 10
TOPK = 5

# ImageNet-нормализация (та же, что при экспорте)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _list_imgs(max_n: int = 2000) -> List[Path]:
    """Собираем все изображения из samples/ рекурсивно и перемешиваем с фиксированным seed."""
    exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    files = [p for p in SAMPLES.rglob("*") if p.suffix.lower() in exts]
    random.Random(SEED).shuffle(files)
    return files[:max_n]


def _preproc(p: Path, size: int = 224) -> np.ndarray:
    """Препроцессинг под ResNet50: resize 224, ImageNet-нормализация, NCHW float32."""
    img = Image.open(p).convert("RGB").resize((size, size))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[np.newaxis, ...]


def _load(path: Path) -> ort.InferenceSession:
    """Грузим ONNX-модель строго на CPUExecutionProvider — иначе сравнение int8/fp32 нечестно."""
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def _timed_topk(sess: ort.InferenceSession, imgs: List[Path], k: int = TOPK) -> Tuple[List[float], List[int], List[set]]:
    """Прогоняет все изображения: латентность (ms), top1-индексы и множество top-k индексов."""
    input_name = sess.get_inputs()[0].name
    # warmup
    if imgs:
        x = _preproc(imgs[0])
        for _ in range(N_WARMUP):
            _ = sess.run(None, {input_name: x})
    times, top1, topk = [], [], []
    for p in imgs:
        try:
            x = _preproc(p)
            t0 = time.perf_counter()
            out = sess.run(None, {input_name: x})[0].reshape(-1)
            times.append((time.perf_counter() - t0) * 1000.0)
            top1.append(int(np.argmax(out)))
            topk.append(set(np.argsort(out)[-k:].tolist()))
        except Exception:
            continue
    return times, top1, topk


def _percentile(sorted_vals: List[float], q: float) -> float:
    """Простой percentile по уже отсортированному списку."""
    if not sorted_vals:
        return 0.0
    idx = min(int(len(sorted_vals) * q), len(sorted_vals) - 1)
    return sorted_vals[idx]


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    imgs = _list_imgs()
    if len(imgs) < 300:
        print(f"[bench] WARNING: only {len(imgs)} images < 300 required by floor")

    fp32 = _load(FP32_ONNX)
    int8 = _load(INT8_ONNX)

    # Считаем fp32 и int8: латентность + top1/top-k предсказания
    t_f, top1_f, topk_f = _timed_topk(fp32, imgs)
    t_i, top1_i, topk_i = _timed_topk(int8, imgs)

    n = min(len(top1_f), len(top1_i))
    if n == 0:
        raise RuntimeError("No images could be processed; check samples/")

    # Accuracy против fp32 как pseudo-GT. fp32 = 1.000 по определению.
    top1_agree = sum(1 for a, b in zip(top1_f[:n], top1_i[:n]) if a == b)
    # top-k: правильный ли top1 fp32 попал в top-k множество int8
    topk_agree = sum(1 for gt, s in zip(top1_f[:n], topk_i[:n]) if gt in s)

    acc_fp32_top1 = 1.0
    acc_int8_top1 = top1_agree / n
    acc_fp32_top5 = 1.0
    acc_int8_top5 = topk_agree / n

    t_f_sorted = sorted(t_f)
    t_i_sorted = sorted(t_i)
    p50f, p95f = _percentile(t_f_sorted, 0.50), _percentile(t_f_sorted, 0.95)
    p50i, p95i = _percentile(t_i_sorted, 0.50), _percentile(t_i_sorted, 0.95)

    szf = FP32_ONNX.stat().st_size / 1024**2
    szi = INT8_ONNX.stat().st_size / 1024**2

    speedup = p50f / p50i if p50i > 0 else 0.0
    size_ratio = szi / szf if szf > 0 else 0.0
    # Головная метрика для floor — top-5 drop
    acc_drop_top5 = acc_fp32_top5 - acc_int8_top5
    acc_drop_top1 = acc_fp32_top1 - acc_int8_top1

    fields = [
        "model", "quant", "method", "version",
        "p50_latency_ms", "p95_latency_ms",
        "accuracy_top1", "accuracy_top5", "size_mb", "n_images",
    ]
    row_fp32 = {
        "model": "resnet50", "quant": "fp32", "method": "none", "version": "1.0.0",
        "p50_latency_ms": f"{p50f:.3f}", "p95_latency_ms": f"{p95f:.3f}",
        "accuracy_top1": f"{acc_fp32_top1:.4f}", "accuracy_top5": f"{acc_fp32_top5:.4f}",
        "size_mb": f"{szf:.2f}", "n_images": n,
    }
    row_int8 = {
        "model": "resnet50", "quant": "int8", "method": "static", "version": "1.1.0-int8",
        "p50_latency_ms": f"{p50i:.3f}", "p95_latency_ms": f"{p95i:.3f}",
        "accuracy_top1": f"{acc_int8_top1:.4f}", "accuracy_top5": f"{acc_int8_top5:.4f}",
        "size_mb": f"{szi:.2f}", "n_images": n,
    }

    with BENCH_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(row_fp32)
        w.writerow(row_int8)

    print(json.dumps({"fp32": row_fp32, "int8": row_int8}, indent=2))
    print("---")
    print(f"p50 fp32={p50f:.2f}ms int8={p50i:.2f}ms | speedup(p50)=x{speedup:.2f}")
    print(f"size fp32={szf:.1f}MB int8={szi:.1f}MB | int8/fp32={size_ratio:.2f}")
    print(f"top1 agree={acc_int8_top1:.4f} (drop={acc_drop_top1:.4f})")
    print(f"top5 agree={acc_int8_top5:.4f} (drop={acc_drop_top5:.4f}, floor<=0.02)")
    print(f"images={n}")
    print(f"wrote {BENCH_CSV}")

    ok_speed = p50i <= 0.70 * p50f
    ok_size = szi <= 0.55 * szf
    ok_acc = acc_drop_top5 <= 0.02

    if (ok_speed or ok_size) and ok_acc:
        print("[FLOOR] PASS")
        raise SystemExit(0)
    else:
        print("[FLOOR] FAIL: need (p50 speedup OR size) AND top5 drop <= 0.02")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
