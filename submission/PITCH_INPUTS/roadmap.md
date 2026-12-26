# DRISHTI Post-Hackathon Roadmap

## Near Term (Months 1–3)
- Fine-tune YOLO11n / RT-DETR lightweight models on **Indian Driving Dataset (IDD)** to recognize auto-rickshaws, e-rickshaws, and dense multi-rider two-wheelers explicitly.
- Add OpenVINO INT8/FP16 export option alongside ONNX Runtime for Intel CPU/integrated-GPU acceleration on Intel Core i5/UHD 620 edge PCs.
- Conduct annotated field evaluation on 5–10 hours of real Indian municipal CCTV footage with independent traffic engineer review.

## Medium Term (Months 4–6)
- RTSP / ONVIF local NVR stream ingestion scheduler for automated hourly batch auditing without storing raw long-term video.
- Oriented bounding-box / rotated footprint envelopes for long vehicles (buses, trucks) and multi-lane filtering corridors.
- Enhanced night-time and monsoon low-visibility confidence calibration and automated camera-drift re-calibration alerts.

## Long Term (Months 6–12)
- Multi-camera junction handoff across wide urban intersections to eliminate roadside occlusion blind spots.
- Open-standard safety data export (GTFS/GeoJSON hotspot layers) for Smart City ICCC urban planning dashboards.
- Controlled before-and-after evaluation studies in collaboration with road safety research centres (e.g., IIT Madras CoERS).
