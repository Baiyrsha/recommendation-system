# -*- coding: utf-8 -*-
# serving/app.py
# FastAPI + ONNX Runtime + Prometheus метрики
#
# К P1-эндпоинтам добавлен ровно один новый: GET /recommend (recsys top-N).
# Остальные роуты (/health, /models, /models/activate, /metrics, /infer) не менялись,
# кроме защиты /infer от pkl-модели: она не умеет картинки -> 415 вместо 500.

import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from recsys.recommend import Recommender
from serving.registry import registry

app = FastAPI(title="mldevops-foundations-serving", version="1.0.0")

REQUESTS = Counter("inference_requests_total", "Total inference requests", ["endpoint", "method", "status", "model", "version"])
LATENCY = Histogram("inference_latency_seconds", "Inference latency in seconds", ["endpoint", "model", "version"], buckets=(0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5,1.0,2.0))

# --- recsys-метрики (то, чего требует аудит) --------------------------------
RECOMMEND_REQUESTS = Counter(
    "recommend_requests_total",
    "Total /recommend requests",
    ["status", "cold_start"],
)
RECOMMEND_LATENCY = Histogram(
    "recommend_latency_seconds",
    "Latency of GET /recommend in seconds",
    ["cold_start"],
    buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0),
)
RECOMMEND_COVERAGE = Gauge(
    "recommend_coverage_ratio",
    "Catalogue coverage of the evaluated top-10 slate (distinct items / catalogue size)",
)
RECOMMEND_ITEMS = Counter(
    "recommend_items_served_total",
    "Total item slots returned by /recommend",
)

RECSYS_METRICS_PATH = Path(
    os.getenv("RECSYS_METRICS_PATH", "/app/metrics/recsys_metrics.json")
)

# Рекомендатель строится один раз на артефакт: pickle не перечитываем на каждый запрос.
_REC_LOCK = threading.RLock()
_REC_CACHE: Dict[Tuple[str, str, float, int], Recommender] = {}
_COVERAGE_MTIME: float = -1.0


def _init_series() -> None:
    """Создать нулевые серии, чтобы Prometheus видел метрики до первого запроса."""
    for status in ("200", "400", "404", "415", "422", "500", "503"):
        for cold in ("false", "true"):
            RECOMMEND_REQUESTS.labels(status=status, cold_start=cold)
    for cold in ("false", "true"):
        RECOMMEND_LATENCY.labels(cold_start=cold)
    RECOMMEND_COVERAGE.set(0.0)


def _refresh_coverage(force: bool = False) -> None:
    """Подтянуть catalogue coverage из metrics/recsys_metrics.json (файл меняется `make eval`).

    Gauge отражает измеренное покрытие каталога на eval-срезе — то же число, что
    проверяет floor. Обновляем по mtime, чтобы не читать файл на каждый скрейп.
    Порядок источников: metrics-файл (свежий eval) -> eval_metrics из артефакта.
    """
    global _COVERAGE_MTIME
    try:
        mtime = RECSYS_METRICS_PATH.stat().st_mtime if RECSYS_METRICS_PATH.exists() else -1.0
    except OSError:
        mtime = -1.0
    with _REC_LOCK:
        if not force and mtime == _COVERAGE_MTIME:
            return
        _COVERAGE_MTIME = mtime
    value: Optional[float] = None
    if mtime >= 0:
        try:
            payload = json.loads(RECSYS_METRICS_PATH.read_text(encoding="utf-8"))
            if "catalogue_coverage" in payload:
                value = float(payload["catalogue_coverage"])
        except Exception:
            value = None
    if value is None:
        got = registry.get_active("recommender")
        if got is not None:
            meta = (got[0].meta or {}).get("eval_metrics") or {}
            if "catalogue_coverage" in meta:
                value = float(meta["catalogue_coverage"])
    if value is not None:
        RECOMMEND_COVERAGE.set(value)


def get_recommender(name: str = "recommender", version: Optional[str] = None) -> Tuple[Optional[Recommender], Any]:
    """Активный pkl-артефакт -> Recommender (с кэшем по пути/размеру/mtime файла)."""
    got = registry.get(name, version) if version else registry.get_active(name)
    if got is None:
        return None, None
    entry, payload = got
    if entry.kind != "pkl" or not isinstance(payload, dict) or "artifact_format" not in payload:
        return None, entry
    try:
        stat = os.stat(entry.path_model)
        key = (entry.name, entry.version, stat.st_mtime, stat.st_size)
    except OSError:
        key = (entry.name, entry.version, 0.0, 0)
    with _REC_LOCK:
        rec = _REC_CACHE.get(key)
        if rec is None:
            rec = Recommender(payload)
            _REC_CACHE.clear()  # держим в кэше только актуальную версию каждого артефакта
            _REC_CACHE[key] = rec
    return rec, entry


_init_series()
_refresh_coverage(force=True)


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/models")
def list_models():
    return {"models": registry.list()}

@app.post("/models/activate/{name}/{version}")
def activate_model(name: str, version: str):
    ok = registry.activate(name, version)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Model not found: {name}/{version}")
    return {"status": "activated", "name": name, "version": version, "active": True}

@app.get("/metrics")
def metrics():
    _refresh_coverage()
    return PlainTextResponse(content=generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


@app.get("/recommend")
def recommend(
    user_id: int = Query(..., description="MovieLens user id; неизвестный id -> popularity fallback"),
    n: int = Query(10, ge=1, le=100, description="сколько рекомендаций вернуть"),
):
    """Top-N рекомендации для пользователя.

    Единственный добавленный к P1 эндпоинт. Неизвестный user_id не ломает ответ:
    отдаётся train-only popularity (cold_start=true), см. recsys/recommend.py.
    """
    endpoint = "recommend"
    t0 = time.perf_counter()
    rec, entry = get_recommender()
    if rec is None:
        RECOMMEND_REQUESTS.labels(status="503", cold_start="false").inc()
        RECOMMEND_LATENCY.labels(cold_start="false").observe(time.perf_counter() - t0)
        REQUESTS.labels(endpoint=endpoint, method="GET", status="503", model="recommender", version="unknown").inc()
        raise HTTPException(
            status_code=503,
            detail="recommender не загружен: нет models/recommender/1.0.0/model.pkl (выполните `make eval`)",
        )
    try:
        payload = rec.recommend(user_id, n=n)
    except Exception as exc:  # pragma: no cover - защита от неожиданного артефакта
        RECOMMEND_REQUESTS.labels(status="500", cold_start="false").inc()
        RECOMMEND_LATENCY.labels(cold_start="false").observe(time.perf_counter() - t0)
        REQUESTS.labels(endpoint=endpoint, method="GET", status="500", model=entry.name, version=entry.version).inc()
        raise HTTPException(status_code=500, detail=f"recommend error: {exc}")

    cold = "true" if payload.get("cold_start") else "false"
    RECOMMEND_REQUESTS.labels(status="200", cold_start=cold).inc()
    RECOMMEND_LATENCY.labels(cold_start=cold).observe(time.perf_counter() - t0)
    REQUESTS.labels(endpoint=endpoint, method="GET", status="200", model=entry.name, version=entry.version).inc()
    RECOMMEND_ITEMS.inc(int(payload.get("n", 0)))
    payload["model"] = f"{entry.name}/{entry.version}"
    return JSONResponse(content=payload, status_code=200)

def _preprocess_cls(img: Image.Image, size: int = 224) -> np.ndarray:
    img = img.convert("RGB").resize((size, size))
    arr = np.array(img).astype(np.float32)/255.0
    mean = np.array([0.485,0.456,0.406], dtype=np.float32); std = np.array([0.229,0.224,0.225], dtype=np.float32)
    arr = (arr-mean)/std
    return arr.transpose(2,0,1)[np.newaxis,...]

def _postprocess_cls(logits: np.ndarray, topk: int = 5):
    logits = logits.reshape(-1)
    exp = np.exp(logits - np.max(logits)); probs = exp/np.sum(exp)
    idx = np.argsort(probs)[::-1][:topk]
    return [{"class_id": int(i), "score": float(probs[i])} for i in idx]

def _preprocess_det(img: Image.Image, size: int = 640):
    """Letterbox-преобразование под YOLOv8n: сохраняем пропорции, дополняем серым (114).
    Возвращает тензор NCHW float32 и словарь для обратного маппинга координат боксов
    на исходное изображение (ponyimae letterbox: scale + pad_x/pad_y)."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    res = Image.new("RGB", (size, size), (114, 114, 114))
    res.paste(img.resize((nw, nh)), (pad_x, pad_y))
    arr = np.array(res).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)[np.newaxis, ...]
    meta = {"orig_w": w, "orig_h": h, "scale": scale, "pad_x": pad_x, "pad_y": pad_y}
    return arr, meta


def _postprocess_det(out: np.ndarray, meta: dict, conf_th: float = 0.25, iou_th: float = 0.45, max_det: int = 100):
    """Парсит вывод YOLOv8n ONNX (форма [1, 84, 8400]: 4 координаты + 80 скоров классов),
    применяет порог уверенности и NMS, возвращает боксы в координатах исходного изображения."""
    if out.ndim == 3:
        out = out[0]
    # out: [84, 8400] -> [8400, 84]
    preds = out.T
    box_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(class_ids)), class_ids]

    keep = scores >= conf_th
    box_xywh, scores, class_ids = box_xywh[keep], scores[keep], class_ids[keep]
    if len(box_xywh) == 0:
        return []

    # xywh (center) -> xyxy
    x1 = box_xywh[:, 0] - box_xywh[:, 2] / 2
    y1 = box_xywh[:, 1] - box_xywh[:, 3] / 2
    x2 = box_xywh[:, 0] + box_xywh[:, 2] / 2
    y2 = box_xywh[:, 1] + box_xywh[:, 3] / 2
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # NMS
    order = scores.argsort()[::-1]
    boxes, scores, class_ids = boxes[order], scores[order], class_ids[order]
    keep_idx = []
    idx = np.arange(len(boxes))
    while idx.size > 0 and len(keep_idx) < max_det:
        i = idx[0]
        keep_idx.append(i)
        if idx.size == 1:
            break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        idx = rest[iou <= iou_th]

    # Обратный маппинг на исходное изображение (снимаем letterbox)
    scale, pad_x, pad_y = meta["scale"], meta["pad_x"], meta["pad_y"]
    results = []
    for i in keep_idx:
        bx1 = (boxes[i, 0] - pad_x) / scale
        by1 = (boxes[i, 1] - pad_y) / scale
        bx2 = (boxes[i, 2] - pad_x) / scale
        by2 = (boxes[i, 3] - pad_y) / scale
        bx1 = float(np.clip(bx1, 0, meta["orig_w"]))
        by1 = float(np.clip(by1, 0, meta["orig_h"]))
        bx2 = float(np.clip(bx2, 0, meta["orig_w"]))
        by2 = float(np.clip(by2, 0, meta["orig_h"]))
        results.append({
            "class_id": int(class_ids[i]),
            "score": round(float(scores[i]), 4),
            "bbox_xyxy": [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)],
        })
    return results

@app.post("/infer/{name}/{version}")
async def infer(name: str, version: str, file: UploadFile = File(...)):
    endpoint = "infer"; t0 = time.perf_counter()
    got = registry.get(name, version)
    if got is None:
        REQUESTS.labels(endpoint=endpoint, method="POST", status="404", model=name, version=version).inc()
        LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
        raise HTTPException(status_code=404, detail=f"Model not found: {name}/{version}")
    entry, sess = got; task = (entry.meta or {}).get("task","unknown")
    if entry.kind != "onnx":
        # pkl-модель (recsys ALS) не принимает изображения: это не ошибка сервера.
        REQUESTS.labels(endpoint=endpoint, method="POST", status="415", model=name, version=version).inc()
        LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
        raise HTTPException(
            status_code=415,
            detail=f"Модель {name}/{version} типа '{entry.kind}' не является image-моделью; используйте GET /recommend",
        )
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        REQUESTS.labels(endpoint=endpoint, method="POST", status="400", model=name, version=version).inc()
        LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
        raise HTTPException(status_code=400, detail="Invalid image")
    try:
        if task == "classification":
            inp = _preprocess_cls(img); iname = sess.get_inputs()[0].name if sess.get_inputs() else "input"
            out = sess.run(None,{iname:inp})[0]; res = {"model":f"{name}/{version}","task":task,"predictions":_postprocess_cls(out)}
            status="200"
        elif task == "detection":
            inp, meta = _preprocess_det(img)
            iname = sess.get_inputs()[0].name if sess.get_inputs() else "images"
            out = sess.run(None, {iname: inp})[0]
            boxes = _postprocess_det(out, meta)
            res = {"model": f"{name}/{version}", "task": task, "detections": boxes, "count": len(boxes)}
            status = "200"
        else:
            inp = _preprocess_cls(img); iname = sess.get_inputs()[0].name if sess.get_inputs() else "input"
            out = sess.run(None,{iname:inp})[0]; res = {"model":f"{name}/{version}","task":task,"predictions":_postprocess_cls(out)}
            status="200"
    except Exception as e:
        REQUESTS.labels(endpoint=endpoint, method="POST", status="500", model=name, version=version).inc()
        LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")
    REQUESTS.labels(endpoint=endpoint, method="POST", status=status, model=name, version=version).inc()
    LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
    return JSONResponse(content=res, status_code=int(status))
