# -*- coding: utf-8 -*-
# export_resnet50.py
from pathlib import Path
import torch
import torchvision.models as models

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "models" / "resnet50" / "1.0.0"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ONNX_PATH = OUT_DIR / "model.onnx"

def main():
    print(f"[export_resnet50] -> {ONNX_PATH}")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.eval()
    dummy = torch.randn(1,3,224,224)
    with torch.no_grad():
        torch.onnx.export(model,dummy,str(ONNX_PATH),input_names=["input"],output_names=["output"],opset_version=17,dynamic_axes={"input":{0:"batch"},"output":{0:"batch"}},do_constant_folding=True)
    print("[export_resnet50] done")

if __name__ == "__main__":
    main()
