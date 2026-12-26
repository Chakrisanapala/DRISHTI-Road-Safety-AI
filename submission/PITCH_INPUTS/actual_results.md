# DRISHTI Actual Measured Results

All numbers below come directly from executing `backend\.venv\Scripts\python.exe -m pytest -v` and `backend\.venv\Scripts\python.exe scripts\run_benchmark.py` on Windows 11 (`Intel Core i5`, 8 logical CPUs, 15.85 GB RAM, **CPU-only, no discrete GPU**).

## 1. Automated Verification Suite
- **Pytest Result:** **10 / 10 tests passed** (`pytest` exit code `0`, 19.99 s).
- **Frontend Build:** `tsc && vite build` passed with zero TypeScript or bundler errors.

## 2. Deterministic 10-Scenario Synthetic Evaluation (`DRISHTI` vs. Distance Baseline)
Evaluated across 10 reproducible scenarios (4 true conflict scenarios + 6 safe/edge/degraded scenarios):

| System | TP | FP | FN | TN | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DRISHTI (TTC + PET + Rider Disambiguation)** | **4** | **0** | **0** | **6** | **1.000** | **1.000** | **1.000** |
| **Distance Baseline ($d \le 2.5\text{ m}$)** | 4 | 4 | 0 | 2 | 0.500 | 1.000 | 0.667 |

- **Why the Distance Baseline Failed (4 False Positives):** Falsely triggered on `two_road_users_moving_apart`, `parallel_movement` (2.0 m lateral shoulder clearance), `stationary_pedestrian` (kerbside waiting), and `low_confidence_observations`.
- **Closed-Form Analytical TTC Error (3 kinematic test cases):** Mean Absolute Error = **0.0071 s** (`head_on = 0.0 s`, `stationary_target = 0.0 s`, `perpendicular_crossing = 0.0213 s`).
- **Controlled Simultaneous-Occupancy PET Error:** **0.000 s** on `dangerous_motorcycle_pedestrian_crossing` and `simultaneous_conflict_zone_occupancy`.

## 3. Real Public Video CPU Benchmark (`queens_crosswalk_sample.mp4`)
- **Clip:** Wikimedia Commons `CC BY-SA 4.0` (Minh Nguyen), `640x360`, `12.833 s`, `30 FPS`, sampled at `5 FPS` (`65` sampled frames).
- **YOLO11n PyTorch CPU:** `106.83 ms/frame` mean (`P95 = 118.38 ms`), **6.95 effective FPS**, Peak Process RSS = **396.15 MB**, `144` detections (`16` pedestrian detections, `2` two-wheeler detections, `126` vehicle detections).
- **YOLO11n ONNX Runtime CPU:** `113.75 ms/frame` mean (`P95 = 125.56 ms`), **6.85 effective FPS**, Peak Process RSS = **500.70 MB**, `148` detections (`20` pedestrian detections, `1` two-wheeler detection, `127` vehicle detections).

> *Note:* Real-world field F1 requires locally annotated municipal CCTV clips with measured ground-plane landmarks; the real sample video above ran in explicitly labelled **Uncalibrated Mode** (`is_calibrated_run = False`).
