# -*- coding: utf-8 -*-
# serving/registry.py
# Локальный семантический реестр моделей: models/<name>/<version>/{model.onnx|model.pkl, meta.json}
# discover/list/get/get_active/activate с блокировкой для runtime-switch.
#
# Изменение относительно P1: реестр умеет два типа артефактов.
#   * model.onnx -> ort.InferenceSession (как было: классификация/детекция);
#   * model.pkl  -> обычный pickle-словарь с numpy/scipy-объектами (recsys ALS).
# Тип берётся из meta.json ("type"), но проверяется по фактическому файлу —
# поэтому каталог без весов (например, старые CV-прогоны с одним meta.json)
# просто не попадает в реестр, а не роняет сервис.

import json
import os
import pickle
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import onnxruntime as ort

MODELS_ROOT = Path(os.getenv("MODELS_ROOT", "/app/models"))

MODEL_FILES = {"onnx": "model.onnx", "pkl": "model.pkl"}
DEFAULT_META = {"type": "onnx", "framework": "unknown", "task": "unknown", "metric": "unknown"}


@dataclass
class ModelEntry:
    name: str
    version: str
    path_model: str
    path_meta: str
    meta: dict
    active: bool = False

    @property
    def kind(self) -> str:
        """Тип артефакта: "onnx" или "pkl" (по расширению фактического файла)."""
        return "pkl" if self.path_model.endswith(".pkl") else "onnx"

    @property
    def path_onnx(self) -> str:
        """Совместимость с P1: тот же путь, что и path_model."""
        return self.path_model


class ModelRegistry:
    def __init__(self, models_root: Path = MODELS_ROOT):
        self.models_root = models_root
        self._lock = threading.RLock()
        self._payloads: Dict[Tuple[str, str], Any] = {}
        self._entries: Dict[Tuple[str, str], ModelEntry] = {}
        self._active_by_name: Dict[str, str] = {}
        self.discover()

    def discover(self) -> None:
        with self._lock:
            self._payloads.clear()
            self._entries.clear()
            self._active_by_name.clear()
            if not self.models_root.exists():
                return
            for name_dir in sorted(self.models_root.iterdir()):
                if not name_dir.is_dir():
                    continue
                name = name_dir.name
                for ver_dir in sorted(name_dir.iterdir()):
                    if not ver_dir.is_dir():
                        continue
                    version = ver_dir.name
                    meta_path = ver_dir / "meta.json"
                    if not meta_path.exists():
                        continue
                    try:
                        with meta_path.open("r", encoding="utf-8") as f:
                            meta = json.load(f)
                    except Exception:
                        meta = dict(DEFAULT_META)
                    model_path = self._model_file(ver_dir, meta)
                    if model_path is None:
                        # Каталог без весов (например, meta.json от CV-прогона) — пропускаем.
                        continue
                    try:
                        payload = self._load_payload(model_path)
                    except Exception as exc:  # битый/несовместимый артефакт не должен ронять старт
                        print(f"[registry] пропускаю {name}/{version}: {exc}", file=sys.stderr)
                        continue
                    key = (name, version)
                    self._entries[key] = ModelEntry(
                        name=name,
                        version=version,
                        path_model=str(model_path),
                        path_meta=str(meta_path),
                        meta=meta,
                        active=False,
                    )
                    self._payloads[key] = payload
            for key, entry in self._entries.items():
                name, ver = key
                if name not in self._active_by_name:
                    self._active_by_name[name] = ver
                    entry.active = True
                else:
                    entry.active = (ver == self._active_by_name[name])

    @staticmethod
    def _model_file(ver_dir: Path, meta: dict) -> Optional[Path]:
        """Файл весов: сначала тот, что объявлен в meta["type"], иначе любой известный."""
        declared = (meta or {}).get("type")
        order = ["pkl", "onnx"] if declared == "pkl" else ["onnx", "pkl"]
        for kind in order:
            candidate = ver_dir / MODEL_FILES[kind]
            if candidate.exists():
                return candidate
        return None

    @staticmethod
    def _load_payload(model_path: Path) -> Any:
        if model_path.suffix == ".pkl":
            # Артефакт собран нашим же eval.py: словарь numpy/scipy-объектов.
            with model_path.open("rb") as fh:
                return pickle.load(fh)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )

    def list(self) -> List[dict]:
        with self._lock:
            res = []
            for key, entry in self._entries.items():
                res.append({
                    "name": entry.name,
                    "version": entry.version,
                    "type": (entry.meta or {}).get("type", entry.kind),
                    "active": entry.active,
                })
            return res

    def get(self, name: str, version: str) -> Optional[Tuple[ModelEntry, Any]]:
        with self._lock:
            key = (name, version)
            if key not in self._entries or key not in self._payloads:
                return None
            return self._entries[key], self._payloads[key]

    def get_active(self, name: str) -> Optional[Tuple[ModelEntry, Any]]:
        with self._lock:
            ver = self._active_by_name.get(name)
            if not ver:
                return None
            return self.get(name, ver)

    def activate(self, name: str, version: str) -> bool:
        with self._lock:
            key = (name, version)
            if key not in self._entries:
                return False
            for k, e in self._entries.items():
                if e.name == name:
                    e.active = False
            self._entries[key].active = True
            self._active_by_name[name] = version
            return True


registry = ModelRegistry()
