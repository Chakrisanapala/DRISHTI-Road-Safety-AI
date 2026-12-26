# DRISHTI — AI-Powered Near-Miss Detection and Predictive Road Safety Intelligence

> **Tagline:** *Detect the danger before it becomes an accident.*  
> **Hackathon:** IIT Madras Road Safety Innovation Challenge and Hackathon 2027  
> **Selected Theme:** Two-Wheeler Rider and Pedestrian Safety  
> **Author:** Sanapala Chakradhar — B.Tech Artificial Intelligence and Data Science, Amrita Vishwa Vidyapeetham, Nagercoil Campus ([GitHub](https://github.com/Chakrisanapala))

---

## 1. Theme and Problem

India faces one of the world's highest vulnerable road user (VRU) burdens. According to the Ministry of Road Transport and Highways (**MoRTH**) *Road Accidents in India – 2023* report:
- **4,80,583** total road accidents, **1,72,890** fatalities, and **4,62,825** injuries were reported in 2023.
- **Two-wheeler riders** accounted for the highest fatality share at **44.8%**.
- **Pedestrians** accounted for **20.4%** of fatalities—together representing **65.2%** of all road deaths.

Conventional road safety engineering relies heavily on post-crash police records, which only highlight hazardous locations *after* severe injuries or fatalities accumulate. Frequent near-miss conflicts between weaving motorcycles and crossing pedestrians at unsignalized intersections and mid-block crossings go unrecorded.

---

## 2. Solution Overview

**DRISHTI** is an offline, **CPU-first** computer vision and surrogate road safety analytics platform that analyses traffic video locally to detect, explain, and map dangerous interactions between pedestrians and two-wheelers before collisions occur.

Key capabilities across **8 interactive modules**:
1. **Overview Dashboard:** Database-driven KPIs, near-misses per 100 eligible interactions, risk severity distribution, timeline, data quality indicators, and strict separation of real footage vs. synthetic demo runs.
2. **Video Analysis:** Drag-and-drop MP4/AVI/MOV/WEBM upload, configurable frame sampling and confidence, cooperative job cancellation, live progress, synchronized HTML5 Canvas trajectory overlays, and H.264 annotated MP4 export.
3. **Calibration Studio:** Interactive 4+ point planar homography calibration, road/crosswalk polygon drawing, degenerate geometry rejection (collinear, duplicate, twisted/horizon-grazing points), top-down Bird's-Eye View (BEV) ground-plane preview, and explicit uncalibrated mode.
4. **Near-Miss Explorer:** Search, filters, privacy-masked evidence frames, short video clips, interactive SVG trajectory replay, TTC/PET explanations, and human-in-the-loop review (`Confirmed`, `Rejected`, `False Positive`).
5. **Risk Heatmap:** Spatial conflict density overlay vs. traffic exposure volume vs. exposure-normalized conflict rate (`conflicts / 100 tracked observations`), plus zone-wise counts and PNG export.
6. **Intervention Simulator:** Experimental counterfactual scenario analysis (approach speed scaling, pedestrian timing shift, crosswalk offset, gap buffer) clearly labelled as hypothetical with stated kinematic assumptions.
7. **Analytics & Reports:** Road user breakdown, PET/TTC histograms, location comparisons, CSV export, and professional ReportLab PDF safety audit reports.
8. **Data & System Settings:** Configurable provisional risk thresholds, ONNX Runtime toggle, retention cleanup, record deletion, and live CPU/RAM diagnostics.

---

## 3. How It Works

![DRISHTI System Architecture](submission/PITCH_INPUTS/architecture.png)

1. **Streaming Video Ingestion (`backend/app/detection/detector.py`):** Validates uploaded media, extracts FPS/resolution/duration, builds a preview thumbnail, and streams frames with bounded memory.
2. **Detection & Rider Disambiguation (`backend/app/detection/rider_association.py`):** Runs lightweight YOLO11n (`yolo11n.pt` or `yolo11n.onnx`) on CPU for `person`, `motorcycle`, `bicycle`, `car`, `bus`, and `truck`. A geometric Intersection-over-Person (IoP) + lateral alignment + posture scorer classifies `person` boxes as `pedestrian`, `motorcycle_rider`, `cyclist`, or `ambiguous_person_rider` (preventing false self-conflicts with a rider's own two-wheeler).
3. **Variable-$\Delta t$ ByteTrack (`backend/app/tracking/bytetrack.py`):** Two-stage Kalman + Hungarian IoU matcher maintains track IDs across temporary occlusions using actual inter-frame timestamps $\Delta t$.
4. **Planar Homography Calibration (`backend/app/calibration/homography.py`):** Projects ground-contact points $(u, v)$ to world metres $(X, Y)$ when valid calibration exists; otherwise withholds metric speeds, TTC, and PET.
5. **Surrogate Safety Engine (`backend/app/safety/`):**
   - **TTC & $t_{\text{CPA}}$ (`ttc.py`):** Distinguishes closest approach time ($t_{\text{CPA}}$) from actual envelope collision onset (`TTC`) and cleanly rejects zero relative velocity, diverging vectors (negative collision time), parallel lateral clearance, and safe kerbside stationary pedestrians.
   - **PET (`pet.py`):** Interpolates exact entry/exit timestamps across defined crosswalk zones and swept trajectory footprints, distinguishing simultaneous occupancy (`PET = 0.0 s`) from sequential gaps.
   - **Risk Classification & Deduplication (`risk_classifier.py`, `engine.py`):** Clusters frame-level interactions into deduplicated events under provisional configurable thresholds (Hydén 1987; Allen et al. 1978; Gettman & Head 2003 SSAM; Johnsson et al. 2018; Kathuria & Vedagiri 2020).

---

## 4. Setup and Run

### Hardware Requirements
- **Tested Target:** Windows 11, Intel Core i5-8350U (8 logical CPUs), Intel UHD Graphics 620 (no discrete GPU), 16 GB RAM.
- **Software:** Python 3.11 or 3.12, Node.js 18+ (tested on Node 24.17), npm.

### One-Command Windows Setup & Launch
```bat
git clone https://github.com/Chakrisanapala/DRISHTI-Road-Safety-AI.git
cd DRISHTI
setup.bat
start.bat
```
- **Frontend UI:** `http://127.0.0.1:5173`
- **Backend Swagger Docs:** `http://127.0.0.1:8000/docs`

### Manual Step-by-Step Setup
```powershell
copy .env.example .env
uv venv backend\.venv --python 3.11
uv pip install --python backend\.venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt
backend\.venv\Scripts\python.exe scripts\fetch_models.py --export-onnx
backend\.venv\Scripts\python.exe scripts\fetch_samples.py
cd frontend; npm install; cd ..
```
To run manually:
```powershell
# Terminal 1 (Backend)
cd backend; .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 (Frontend)
cd frontend; npm run dev -- --host 127.0.0.1 --port 5173
```

---

## 5. Data or Components

- **Public Sample Footage (`data/samples/`):** Includes a `12.833 s` (`640x360`) CC BY-SA 4.0 intersection clip (`queens_crosswalk_sample.mp4` by Minh Nguyen, Wikimedia Commons) for out-of-the-box real-video CPU testing. See [data/samples/ATTRIBUTION.md](data/samples/ATTRIBUTION.md).
- **Deterministic Synthetic Scenario Suite (`data/synthetic/`):** 10 reproducible ground-truth scenarios (`safe_pedestrian_crossing`, `dangerous_motorcycle_pedestrian_crossing`, `two_road_users_moving_apart`, `parallel_movement`, `stationary_pedestrian`, `simultaneous_conflict_zone_occupancy`, `temporary_tracking_loss`, `multiple_motorcycles_and_pedestrians`, `low_confidence_observations`, `invalid_calibration`). Synthetic demo results are strictly isolated from real video results.
- **External Research Datasets (Not Redistributed):** Users may point DRISHTI to locally licensed footage from the **Indian Driving Dataset (IDD)** (IIIT Hyderabad, academic non-commercial license) or **inD Intersection Dataset** (RWTH Aachen, academic non-commercial license).
- **Model Weights (`models/`):** Ultralytics `yolo11n.pt` (AGPL-3.0) and exported `yolo11n.onnx`, downloaded automatically via `scripts/fetch_models.py`.

---

## 6. Results

### Reproduction Commands
```powershell
cd backend; .venv\Scripts\python.exe -m pytest -v; cd ..
backend\.venv\Scripts\python.exe scripts\run_benchmark.py
```

### Verified Measurements (CPU-Only, Intel Core i5 / 16 GB RAM)
- **Automated Tests (`pytest`):** **10 / 10 passed** (`results/test_results.md`).
- **10-Scenario Synthetic Evaluation vs. Distance Baseline ($d \le 2.5\text{ m}$):**
  - **DRISHTI:** Precision = **1.000**, Recall = **1.000**, F1 = **1.000** (`TP=4, FP=0, FN=0, TN=6`).
  - **Distance Baseline:** Precision = **0.500**, Recall = **1.000**, F1 = **0.667** (`4` false positives on diverging, parallel, kerbside-stationary, and low-confidence scenarios).
  - **Closed-Form Analytical TTC Error:** Mean Absolute Error = **0.0071 s**.
  - **Simultaneous-Occupancy PET Error:** **0.000 s**.
- **Real Sample Video CPU Throughput (`queens_crosswalk_sample.mp4`, 65 sampled frames @ 5 FPS):**
  - **PyTorch CPU:** `106.83 ms/frame` mean (`6.95` effective FPS), Peak RSS = `396.15 MB`, `144` detections.
  - **ONNX Runtime CPU:** `113.75 ms/frame` mean (`6.85` effective FPS), Peak RSS = `500.70 MB`, `148` detections.

### Application Screenshots
| Overview Dashboard | Video Analysis & Overlays |
| :---: | :---: |
| ![Overview Dashboard](submission/PITCH_INPUTS/dashboard_screenshot.png) | ![Video Analysis](submission/PITCH_INPUTS/video_analysis_screenshot.png) |

| Near-Miss Explorer | Spatial Risk Heatmap |
| :---: | :---: |
| ![Near-Miss Explorer](submission/PITCH_INPUTS/near_miss_screenshot.png) | ![Risk Heatmap](submission/PITCH_INPUTS/heatmap_screenshot.png) |

### Known Limitations
- Quantitative precision/recall is currently measured on 10 deterministic synthetic scenarios; field F1 requires locally annotated Indian CCTV footage with surveyed ground points.
- Monocular 4-point planar homography degrades on sloped roads or vibrating cameras; uncalibrated feeds withhold metric TTC/PET.
- Off-the-shelf COCO YOLO11n does not include an explicit `auto-rickshaw` class without fine-tuning on datasets such as IDD, and performance degrades in heavy rain or night glare.
- Provisional severity thresholds classify surrogate conflict severity only—not crash probability. The Intervention Simulator outputs hypothetical counterfactual calculations only.

---

## 7. Demo and Pitch Links

- **GitHub Repository:** https://github.com/Chakrisanapala/DRISHTI-Road-Safety-AI
- **Two-Minute Demo Script:** [submission/DRISHTI_Demo_Script.md](submission/DRISHTI_Demo_Script.md)
- **Pitch Deck Support Package:** [submission/PITCH_INPUTS/](submission/PITCH_INPUTS/)
- **Reproducible Project Archive:** [submission/DRISHTI_Project.zip](submission/DRISHTI_Project.zip)

---

## 8. Team

- **Sanapala Chakradhar** — Sole Developer & Researcher (B.Tech Artificial Intelligence and Data Science, Amrita Vishwa Vidyapeetham, Nagercoil Campus) — [GitHub](https://github.com/Chakrisanapala)

### Third-Party Contributions, Licences & AI Disclosure
- **Libraries & Licences:** FastAPI (MIT), SQLAlchemy (MIT), Pydantic (MIT), OpenCV (Apache 2.0), SciPy/NumPy/Pandas/Shapely (BSD), ReportLab (BSD), React/Vite/Tailwind/Recharts (MIT), Ultralytics YOLO11n (AGPL-3.0), ONNX Runtime (MIT).
- **Sample Footage Attribution:** `queens_crosswalk_sample.mp4` by Minh Nguyen via Wikimedia Commons (`CC BY-SA 4.0`).
- **AI Assistance Disclosure:** Software design, implementation, automated verification scripts, and documentation drafting were performed with AI coding assistance (Gemini / Antigravity agentic engineering workflow), with all code, unit tests, CPU benchmarks, and UI screenshots locally executed and verified.

### References
1. Ministry of Road Transport and Highways (MoRTH), *Road Accidents in India – 2023*, Government of India (https://morth.nic.in/).
2. WHO, *Global Status Report on Road Safety 2023*.
3. Allen, B. L., Shin, B. T., & Cooper, P. J. (1978), *Analysis of Traffic Conflicts and Collisions*, Transportation Research Record 667, pp. 67–74.
4. Hydén, C. (1987), *The Development of a Method for Traffic Safety Evaluation: The Swedish Traffic Conflicts Technique*, Bulletin 70, Lund University.
5. Gettman, D., & Head, L. (2003), *Surrogate Safety Measures from Traffic Simulation Models*, FHWA-RD-03-050 (SSAM).
6. Laureshyn, A., Svensson, Å., & Hydén, C. (2010), *Accident Analysis & Prevention*, 42(6), 1637–1646.
7. Johnsson, C., Laureshyn, A., & De Ceunynck, T. (2018), *Transport Reviews*, 38(6), 765–785.
8. Kathuria, A., & Vedagiri, P. (2020), *Accident Analysis & Prevention* (Indian mixed-traffic pedestrian-vehicle conflicts).
9. Zhang, Y. et al. (2022), *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
