# DRISHTI Software Architecture

## Overview
DRISHTI is structured as a modular, CPU-first monorepo separating computer vision inference, multi-object tracking, projective geometry calibration, surrogate safety math, REST persistence, and interactive visual analytics.

```
DRISHTI/
├── backend/app/
│   ├── core/          # Settings, SQLite WAL database engine, session lifecycle
│   ├── models/        # 11 SQLAlchemy relational entities
│   ├── schemas/       # Pydantic v2 request/response validation schemas
│   ├── detection/     # Video inspection, YOLO11n PyTorch/ONNX, rider disambiguation
│   ├── tracking/      # Two-stage variable-dt ByteTrack + Kalman filter
│   ├── calibration/   # 4+ point planar homography, degenerate geometry checks, BEV preview
│   ├── safety/        # Envelope TTC/t_CPA, timestamp-interpolated PET, risk classifier, deduplication
│   ├── analytics/     # Spatial exposure-normalized heatmap, counterfactual intervention simulator
│   ├── reports/       # ReportLab PDF safety audit builder & CSV exporter
│   ├── services/      # Streaming bounded-memory pipeline, synthetic suite generator, runtime settings
│   └── api/           # FastAPI REST endpoints + HTTP Range video streaming
├── frontend/src/
│   ├── components/    # DrishtiLogo SVG, Risk/Source/Review badges
│   ├── pages/         # 8 functional analytics modules
│   ├── services/      # Typed API client
│   └── types/         # TypeScript domain interfaces
├── data/              # Samples, synthetic scenarios, calibration JSONs, uploads, outputs
├── models/            # YOLO11n PyTorch (.pt) and ONNX (.onnx) weights (downloaded via setup)
├── scripts/           # Model fetcher, sample fetcher, scientific benchmark, submission packager
├── results/           # Reproducible benchmark outputs (JSON, CSV, Markdown)
└── submission/        # Hackathon deliverables (DOCX, PDF, ZIP, PITCH_INPUTS, checklists)
```

## Processing Flow
1. **Ingestion (`detector.py`)**: Validates file extension, size limit (`250 MB`), codec decodability, extracts FPS/dimensions/timestamps, generates thumbnail, and transcodes `.avi`/`.mov`/`.ogv` inputs to browser-playable H.264 `.mp4` when needed.
2. **Detection & Rider Disambiguation (`detector.py`, `rider_association.py`)**: Samples frames at user-configured FPS (`default 5 FPS`) using bounded memory. YOLO11n detects `person`, `bicycle`, `car`, `motorcycle`, `bus`, and `truck`. Geometric IoP + lateral alignment + posture scoring labels each `person` box as `pedestrian`, `motorcycle_rider`, `cyclist`, or `ambiguous_person_rider`.
3. **Tracking (`bytetrack.py`)**: Associates high-confidence detections in Stage 1 and recovers occluded vulnerable road users via low-confidence detections in Stage 2, using true inter-frame $\Delta t$.
4. **Calibration & Safety Analysis (`homography.py`, `ttc.py`, `pet.py`, `risk_classifier.py`, `engine.py`)**: Projects ground-contact points when valid homography is attached; otherwise restricts execution to labelled Uncalibrated Pixel Mode. Evaluates eligible pairs, deduplicates across frames, generates natural-language explanations, applies privacy blurring to exported evidence frames/clips, and saves all telemetry to SQLite.
