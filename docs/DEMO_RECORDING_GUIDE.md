# DRISHTI Two-Minute Demonstration Recording Guide

## Pre-Recording Checklist
1. Launch DRISHTI locally via `start.bat` (or ensure Backend `http://127.0.0.1:8000` and Frontend `http://127.0.0.1:5173` are running).
2. Confirm the 10 synthetic benchmark scenarios and the `CC BY-SA 4.0` real intersection sample (`queens_crosswalk_sample.mp4`) are loaded in SQLite.
3. Open Chrome/Edge at `1440x900` resolution (`100%` zoom) on the **Overview Dashboard**.
4. Set screen recorder (OBS / Windows Game Bar / ScreenRec / automated Playwright script) to `1280x720` or `1920x1080`, `30 FPS`, H.264 MP4.

## Recording Sequence (< 120 seconds)
- **0:00 – 0:20 (Problem Context):** Start on slide / Overview Dashboard showing real vs. synthetic provenance split and MoRTH 2023 two-wheeler & pedestrian fatality context. Briefly show unrecorded close encounters in real traffic footage.
- **0:20 – 0:45 (Video Analysis & Calibration):** Switch to **Video Analysis**; show annotated playback with YOLO11n bounding boxes, rider disambiguation labels, ByteTrack trails, and **Calibration Studio** 4-point homography + top-down BEV grid.
- **0:45 – 1:10 (Near-Miss Explorer & Heatmap):** Switch to **Near-Miss Explorer**; click the Critical motorcycle-pedestrian crossing event to reveal privacy-masked evidence, TTC, PET, explanation, and human review controls. Switch to **Risk Heatmap** to toggle raw conflict density vs. exposure-normalized rate.
- **1:10 – 1:30 (Intervention Simulator & Analytics):** Switch to **Intervention Simulator**; apply `0.70x` vehicle speed scaling + `+1.2s` pedestrian interval and highlight the **HYPOTHETICAL** warning banner.
- **1:30 – 1:55 (Benchmark Evidence & Pilot Plan):** Show **Analytics & Reports** (ReportLab PDF download) and measured 10-scenario evaluation results vs. the 2.5 m distance baseline, closing with honest limitations and the 2-junction municipal pilot plan.
