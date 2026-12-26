# 12-Week Field Pilot Deployment Plan

## Pilot Objective
Evaluate DRISHTI at **two urban high-risk junctions / mid-block pedestrian crossings** with high two-wheeler and footfall volume in partnership with municipal traffic authorities / Smart City ICCC.

## Phase 1: Site Selection & Ground Calibration (Weeks 1–3)
- Select 2 junctions showing high pedestrian-two-wheeler friction (e.g., school/college zone, bus stop crossing, or market corridor).
- Inspect existing CCTV viewing angles (check ground-plane visibility, height ≥ 4.5 m, minimal camera shake).
- Measure 4+ non-collinear real-world road landmarks (lane markings, zebra corners, kerb edges) in metres and generate validated homography profiles inside DRISHTI Calibration Studio.

## Phase 2: Baseline Data Collection & Threshold Calibration (Weeks 4–8)
- Ingest peak-hour (08:30–10:30, 17:30–19:30) and off-peak footage locally on CPU workstation.
- Conduct human-in-the-loop review in **Near-Miss Explorer** (`Confirmed`, `Rejected`, `False Positive`) to benchmark field precision/recall on local mixed traffic.
- Optionally fine-tune lightweight YOLO11n weights on Indian Driving Dataset (IDD) + locally annotated non-identifying frames to add auto-rickshaw and dense two-wheeler robustness.

## Phase 3: Countermeasure Design & Before-After Evaluation (Weeks 9–12)
- Generate **Exposure-Normalized Risk Heatmaps** and **PDF Safety Audit Reports** distinguishing high traffic volume from high conflict rates.
- Use the **Intervention Simulator** to explore hypothetical effects of speed calming, Leading Pedestrian Intervals (LPI), and zebra setback repositioning.
- Deliver engineering recommendations to traffic authorities and repeat conflict measurement after low-cost civil/signal trials.
