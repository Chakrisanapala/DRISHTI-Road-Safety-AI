# DRISHTI Model Weights

Model weights are excluded from the repository and submission ZIP to keep distribution lightweight and clean.

- Default detector: **YOLO11n** (`yolo11n.pt`) from Ultralytics (AGPL-3.0 / Ultralytics license — verify commercial/academic terms at https://github.com/ultralytics/ultralytics).
- Optional CPU acceleration export: **ONNX Runtime** (`yolo11n.onnx`).

Run `python scripts/fetch_models.py` (or `setup.bat`) to download `yolo11n.pt` from the authorized Ultralytics release channel and optionally export the ONNX model.
