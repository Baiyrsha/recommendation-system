# -*- coding: utf-8 -*-
# serving/registry.py
# Локальный семантический реестр моделей: models/<name>/<version>/{model.onnx, meta.json}
# discover/list/get/get_active/activate с блокировкой для runtime-switch

import json
import os
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import onnxruntime as ort

MODELS_ROOT = Path(os.getenv("MODELS_ROOT", "/app/models"))

@dataclass
class ModelEntry:
    name: str
    version: str
    path_onnx: str
    path_meta: str
    meta: dict
    active: bool = False

class ModelRegistry:
    def __init__(self, models_root: Path = MODELS_ROOT):
        self.models_root = models_root
        self._lock = threading.RLock()
        self._sessions: Dict[Tuple[str, str], ort.InferenceSession] = {}
        self._entries: Dict[Tuple[str, str], ModelEntry] = {}
        self._active_by_name: Dict[str, str] = {}
        self.discover()

    def discover(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._entries.clear()
            self._active_by_name.clear()
            if not self.models_root.exists():
                return
            for name_dir in sorted(self.models_root.iterdir()):
                if not name_dir.is_dir(): continue
                name = name_dir.name
                for ver_dir in sorted(name_dir.iterdir()):
                    if not ver_dir.is_dir(): continue
                    version = ver_dir.name
                    onnx_path = ver_dir / "model.onnx"
                    meta_path = ver_dir / "meta.json"
                    if not onnx_path.exists() or not meta_path.exists():
                        continue
                    try:
                        with meta_path.open("r", encoding="utf-8") as f:
                            meta = json.load(f)
                    except Exception:
                        meta = {"type": "onnx", "framework": "unknown", "task": "unknown", "metric": "unknown"}
                    key = (name, version)
                    entry = ModelEntry(name=name, version=version, path_onnx=str(onnx_path), path_meta=str(meta_path), meta=meta, active=False)
                    self._entries[key] = entry
                    sess = self._load_session(onnx_path)
                    self._sessions[key] = sess
            for key, entry in self._entries.items():
                name, ver = key
                if name not in self._active_by_name:
                    self._active_by_name[name] = ver
                    entry.active = True
                else:
                    entry.active = (ver == self._active_by_name[name])

    def _load_session(self, onnx_path: Path) -> ort.InferenceSession:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    def list(self) -> List[dict]:
        with self._lock:
            res = []
            for key, entry in self._entries.items():
                res.append({"name": entry.name, "version": entry.version, "type": (entry.meta or {}).get("type", "onnx"), "active": entry.active})
            return res

    def get(self, name: str, version: str) -> Optional[Tuple[ModelEntry, ort.InferenceSession]]:
        with self._lock:
            key = (name, version)
            if key not in self._entries or key not in self._sessions: return None
            return self._entries[key], self._sessions[key]

    def get_active(self, name: str) -> Optional[Tuple[ModelEntry, ort.InferenceSession]]:
        with self._lock:
            ver = self._active_by_name.get(name)
            if not ver: return None
            return self.get(name, ver)

    def activate(self, name: str, version: str) -> bool:
        with self._lock:
            key = (name, version)
            if key not in self._entries: return False
            for k, e in self._entries.items():
                if e.name == name: e.active = False
            self._entries[key].active = True
            self._active_by_name[name] = version
            return True

registry = ModelRegistry()
