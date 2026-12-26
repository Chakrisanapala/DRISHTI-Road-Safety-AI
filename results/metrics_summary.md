# DRISHTI Quantitative Evaluation Summary

## Hardware & Execution Environment
- OS: `Windows-10-10.0.26300-SP0`
- Logical CPUs: `8` | RAM: `15.85 GB` | Accelerator: `None (CPU-first execution)`

## 1. Synthetic 10-Scenario Near-Miss Detection vs. Distance Baseline
- **Dataset Size:** 10 deterministic scenarios (4 true conflict scenarios, 6 safe/edge/degraded scenarios).
- **DRISHTI Proposed Engine:** Precision = **1.0**, Recall = **1.0**, F1 = **1.0** (TP=4, FP=0, FN=0, TN=6).
- **Distance Baseline (d <= 2.5 m):** Precision = **0.5**, Recall = **1.0**, F1 = **0.667** (TP=4, FP=4, FN=0, TN=2).
- **Mean TTC Absolute Error (closed-form analytical check):** 0.0071 s
- **Mean PET Absolute Error (measured vs. analytical):** 0.0 s

## 2. Real Public Sample Video CPU Inference Benchmark
- Video: `queens_crosswalk_sample.mp4` (640x360, 12.833s)
- **pytorch_cpu**: 106.83 ms/frame mean (6.95 effective FPS), P95=118.38 ms, Peak RSS=396.15 MB, Detections=144 (Pedestrians=16, Two-Wheelers/Riders=2)
- **onnx_cpu**: 113.75 ms/frame mean (6.85 effective FPS), P95=125.56 ms, Peak RSS=500.7 MB, Detections=148 (Pedestrians=20, Two-Wheelers/Riders=1)
