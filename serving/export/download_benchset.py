# -*- coding: utf-8 -*-
# download_benchset.py
# Скачивает фиксированный набор реальных изображений (Lorem Picsum, seed=42) в samples/benchset/.
# Нужен для честного int8-бенча: >=300 реальных фото, а не синтетический шум,
# на котором argmax fp32 нестабилен и int8-сравнение даёт ложный drop.
# Изображения приводятся к 224x224 и сохраняются в репозиторий, чтобы make bench работал offline.

import io
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "samples" / "benchset"
N_IMAGES = 320
SEED = 42
SIZE = 224


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(BENCH_DIR.glob("*.jpg"))
    if len(existing) >= N_IMAGES:
        print(f"[download] already have {len(existing)} images, skip")
        return

    rng = np.random.default_rng(SEED)
    # Детерминированный набор через /seed/: picsum.photos/seed/{seed}/224/224
    # /seed/ всегда возвращает изображение (в отличие от /id/, где часть id даёт 404),
    # поэтому набор воспроизводим и содержит ровно N_IMAGES реальных фото.

    ok = 0
    for i in range(N_IMAGES):
        out = BENCH_DIR / f"img_{i:03d}.jpg"
        if out.exists():
            ok += 1
            continue
        url = f"https://picsum.photos/seed/mlplatform-{i:03d}/{SIZE}/{SIZE}"
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB").resize((SIZE, SIZE))
            img.save(out, quality=85)
            ok += 1
            if (i + 1) % 50 == 0:
                print(f"[download] {i+1}/{N_IMAGES}")
        except Exception as e:
            print(f"[download] skip seed={i}: {e}")

    print(f"[download] done: {ok} images in {BENCH_DIR}")


if __name__ == "__main__":
    main()
