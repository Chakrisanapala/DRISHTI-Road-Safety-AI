# DRISHTI Development Status

## Completed Features
- **Repository & Windows Environment:** Isolated Python 3.11.16 `.venv` (CPU PyTorch `2.16.0+cpu`, Ultralytics `8.4.261`, ONNX Runtime `1.32.0`, OpenCV `5.1.0`, FastAPI `0.168.5`, SQLAlchemy `2.1.10`, SciPy `1.17.1`, Shapely `2.2.0`, ReportLab `5.2.0`, `python-docx`, `imageio-ffmpeg`, `pytest`); React 18 + TypeScript + Vite 6 + Tailwind CSS + Recharts frontend (`0` npm vulnerabilities, `tsc && vite build` clean).
- **Computer Vision & Tracking Pipeline (`backend/app/detection/`, `backend/app/tracking/`):**
  - Streaming bounded-memory video ingestion (`MP4`, `AVI`, `MOV`, `WEBM`, `OGV`) with validation, FPS/dimension/timestamp extraction, thumbnail export, cooperative job cancellation, and H.264 MP4 browser transcoding.
  - YOLO11n (`yolo11n.pt` + exported `yolo11n.onnx`) prioritizing pedestrians and two-wheelers.
  - Geometric + posture rider-vs-pedestrian disambiguation (`pedestrian`, `motorcycle_rider`, `cyclist`, `ambiguous_person_rider`) with explicit uncertainty flags and self-conflict exclusion.
  - Two-stage variable-$\Delta t$ ByteTrack + Kalman filter preserving IDs across temporary occlusions and pruning unrecovered tail predictions.
- **Camera Calibration & Surrogate Safety Engine (`backend/app/calibration/`, `backend/app/safety/`):**
  - Interactive 4+ point planar homography studio rejecting collinear, duplicate, singular, horizon-grazing, and bow-tie geometries, plus BEV 1 m grid preview.
  - Explicit uncalibrated pixel-only mode that withholds metric speeds, TTC, and PET.
  - Envelope-based `TTC` & `t_CPA` handling zero relative velocity, diverging vectors, parallel movement, stationary pedestrians, negative collision times, and uncertainty.
  - Timestamp-interpolated `PET` across defined crosswalk zones and swept trajectory footprints, separating simultaneous occupancy (`PET = 0.0 s`) from positive gaps.
  - Configurable provisional severity classification (`Critical`, `High`, `Moderate`, `Low`, `Insufficient evidence`), frame-level deduplication, and natural-language explanations.
- **Analytics, Simulator, Privacy & Reporting (`backend/app/analytics/`, `backend/app/reports/`):**
  - Spatial exposure-normalized conflict heatmap separating high traffic volume from high conflict rate.
  - Experimental hypothetical intervention simulator (speed scaling, pedestrian timing shift, crosswalk offset, gap buffer) with stated assumptions.
  - Privacy-masked evidence snapshots/clips (face/plate blurring), local retention cleanup, ReportLab PDF safety report, and CSV export.
  - All 8 React UI modules connected to real FastAPI + SQLite endpoints (`11` relational entities) with strict Real vs. Synthetic separation.
- **Evaluation, Packaging & Documentation:**
  - `10/10` automated unit and API integration tests passing via `pytest`.
  - 10-scenario synthetic suite + Wikimedia Commons `CC BY-SA 4.0` real intersection video benchmarked (`results/benchmark.json`, `results/evaluation.csv`, `results/metrics_summary.md`, `results/test_results.md`, `results/limitations.md`).
  - Official `README.md`, `DRISHTI_Demo_Script.md`, `PITCH_INPUTS/` package, and clean `submission/DRISHTI_Project.zip`.

## In-Progress Features
- None (ready for GitHub push to `Chakrisanapala/DRISHTI-Road-Safety-AI`).

## Failed Tests
- None (`10 passed in 19.99s`, `pytest` exit code `0`).

## Missing Dependencies
- Optional: `ffmpeg` system binary is not globally on PATH, handled automatically via bundled `imageio-ffmpeg` (`0.8.2`) inside `.venv`.

## Remaining Limitations
- See `results/limitations.md` (synthetic vs. field CCTV validation gap, planar homography assumption, COCO class coverage without IDD fine-tuning for auto-rickshaws, CPU-only sub-real-time throughput requiring frame sampling, provisional heuristic thresholds, and hypothetical counterfactual simulator assumptions).

## Actual Benchmark Results
- **10-Scenario Synthetic Evaluation:** DRISHTI Precision = `1.000`, Recall = `1.000`, F1 = `1.000` (`TP=4, FP=0, FN=0, TN=6`) vs. Distance Baseline (`d <= 2.5 m`) Precision = `0.500`, Recall = `1.000`, F1 = `0.667` (`4` false positives).
- **Closed-Form Analytical TTC MAE:** `0.0071 s`.
- **Real Sample Video (`queens_crosswalk_sample.mp4`, `640x360`, 65 sampled frames):**
  - PyTorch CPU: `106.83 ms/frame` mean (`6.95 effective FPS`), Peak RSS = `396.15 MB`, `144` detections.
  - ONNX Runtime CPU: `113.75 ms/frame` mean (`6.85 effective FPS`), Peak RSS = `500.70 MB`, `148` detections.
