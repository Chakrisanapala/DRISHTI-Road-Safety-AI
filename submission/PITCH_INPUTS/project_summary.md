# DRISHTI — Project Summary

- **Project Name:** DRISHTI
- **Full Title:** AI-Powered Near-Miss Detection and Predictive Road Safety Intelligence
- **Tagline:** *Detect the danger before it becomes an accident.*
- **Selected Theme:** Two-Wheeler Rider and Pedestrian Safety (IIT Madras Road Safety Innovation Challenge & Hackathon 2027)
- **Author:** Sanapala Chakradhar (B.Tech AI & Data Science, Amrita Vishwa Vidyapeetham, Nagercoil Campus)

## Executive Summary
India recorded **4,80,583 road accidents** and **1,72,890 fatalities** in 2023 (MoRTH *Road Accidents in India – 2023*). Two-wheeler riders (**44.8%**) and pedestrians (**20.4%**) together accounted for nearly two-thirds (**65.2%**) of all road deaths. Conventional road safety audits wait for crash histories to accumulate before intervening, missing high-frequency near-miss conflicts that precede severe crashes.

**DRISHTI** is an offline, CPU-first computer vision and surrogate safety analytics platform that turns ordinary monocular traffic video into actionable safety intelligence without GPU servers, paid APIs, or cloud upload:
1. **Detection & Rider Disambiguation:** YOLO11n (`yolo11n.pt` / `yolo11n.onnx`) detects pedestrians, motorcycles, bicycles, cars, buses, and trucks, while a geometric IoP + posture scorer separates mounted riders from exposed pedestrians with explicit uncertainty handling.
2. **Variable-$\Delta t$ ByteTrack:** Two-stage Kalman + Hungarian association maintains identities across temporary occlusions using actual frame timestamps.
3. **Validated Camera Calibration:** Interactive 4+ point planar homography studio rejects collinear/bow-tie geometry and enforces an explicit uncalibrated pixel-only mode when metric calibration is absent.
4. **Surrogate Safety Engine:** Computes envelope-based Time-to-Collision (`TTC`), Time-to-Closest-Approach (`t_CPA`), and timestamp-interpolated Post-Encroachment Time (`PET`) across crosswalks and swept footprints—distinguishing simultaneous occupancy (`PET = 0.0 s`) from sequential gaps and avoiding false alarms on diverging, parallel, or kerbside stationary users.
5. **8-Module Intelligence Workstation:** Includes Overview Dashboard, Video Analysis with synchronized Canvas trajectories, Calibration Studio, Near-Miss Explorer with human review & privacy-masked evidence export, Exposure-Normalized Risk Heatmap, Hypothetical Intervention Simulator, Analytics & ReportLab PDF/CSV Exports, and System Diagnostics.
