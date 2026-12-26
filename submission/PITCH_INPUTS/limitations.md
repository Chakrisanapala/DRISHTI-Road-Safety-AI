# DRISHTI Limitations & Honest Disclosures

1. **No Real-World Ground-Truth Conflict Dataset Included:** Precision, recall, F1, and TTC/PET errors are measured on DRISHTI's deterministic 10-scenario synthetic suite. On the included Wikimedia Commons `CC BY-SA 4.0` real intersection clip, YOLO11n inference speed, memory, detections, and tracking stability are measured, while ground-truth metric calibration requires real-world site measurements.
2. **Planar Homography Constraints:** Monocular 4-point homography assumes flat road geometry. Steep slopes, camera vibration, or extreme horizon grazing increase metric projection error.
3. **Constant-Velocity Motion Model:** Instantaneous TTC extrapolates constant velocity vectors; sudden braking or swerving alters real trajectories.
4. **COCO Pretrained Model Scope:** YOLO11n (`yolo11n.pt`) natively detects `person`, `motorcycle`, `bicycle`, `car`, `bus`, and `truck`. Mixed-traffic classes such as three-wheeled auto-rickshaws require fine-tuning on datasets like IIIT-H IDD.
5. **CPU Throughput:** Without a dedicated GPU, CPU execution relies on configurable frame sampling (default 5 FPS) and bounded inference width (640 px) rather than claiming 30+ FPS real-time streaming.
6. **Provisional Heuristic Severity Tiers:** Surrogate safety severity labels are configurable screening tiers, **not** calibrated crash or injury probabilities.
7. **Hypothetical Intervention Simulator:** Counterfactual outputs rescale recorded kinematics and must not be cited as empirically proven accident reductions.
