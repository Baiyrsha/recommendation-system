# -*- coding: utf-8 -*-
# serving/app.py
# FastAPI + ONNX Runtime + Prometheus метрики

import io
import time
from typing import Optional

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from serving.registry import registry

app = FastAPI(title="mldevops-foundations-serving", version="1.0.0")

REQUESTS = Counter("inference_requests_total", "Total inference requests", ["endpoint", "method", "status", "model", "version"])
LATENCY = Histogram("inference_latency_seconds", "Inference latency in seconds", ["endpoint", "model", "version"], buckets=(0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5,1.0,2.0))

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
    return PlainTextResponse(content=generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)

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
