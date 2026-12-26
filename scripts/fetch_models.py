"""Download official YOLO11n model weights and optionally export ONNX for CPU inference."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch DRISHTI YOLO11n weights")
    parser.add_argument("--export-onnx", action="store_true", help="Also export yolo11n.onnx for CPU acceleration")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    pt_target = models_dir / "yolo11n.pt"
    onnx_target = models_dir / "yolo11n.onnx"

    from ultralytics import YOLO

    if pt_target.exists():
        print(f"Found existing weights: {pt_target}")
        model = YOLO(str(pt_target))
    else:
        print("Downloading YOLO11n weights from Ultralytics authorized release...")
        model = YOLO("yolo11n.pt")
        local_pt = Path("yolo11n.pt")
        if local_pt.exists():
            local_pt.replace(pt_target)
            model = YOLO(str(pt_target))
        print(f"Saved weights to: {pt_target}")

    if args.export_onnx and not onnx_target.exists():
        print("Exporting ONNX CPU model (imgsz=640)...")
        exported = Path(str(model.export(format="onnx", imgsz=640, simplify=False)))
        if exported.exists() and exported.resolve() != onnx_target.resolve():
            exported.replace(onnx_target)
        print(f"Saved ONNX model to: {onnx_target}")


if __name__ == "__main__":
    main()
