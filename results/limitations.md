# DRISHTI Measured Limitations & Failure Modes

1. **Synthetic vs. Field Validation:** Quantitative precision/recall (10 scenarios) is measured on controlled synthetic trajectories; real-world field F1 requires locally annotated CCTV conflict datasets with ground-truth camera survey measurements.
2. **Planar Homography Assumption:** Distance, speed, TTC, and PET depend on accurate 4+ point flat-ground homography. Uncalibrated camera footage cannot produce metric outputs, and steep road grades or camera shake introduce projection errors.
3. **Constant-Velocity TTC Horizon:** Instantaneous TTC assumes road users maintain current velocity vectors; sudden braking or swerving by riders invalidates long-horizon constant-velocity extrapolation.
4. **Pretrained COCO Weights on Mixed Indian Traffic:** Off-the-shelf YOLO11n detects standard `person`, `motorcycle`, `bicycle`, `car`, `bus`, and `truck`, but does not distinguish auto-rickshaws as a dedicated class without fine-tuning on datasets such as IDD, and accuracy degrades in heavy night glare or monsoon rain.
5. **CPU Inference Throughput:** On laptop Intel Core i5 / UHD 620 hardware without a discrete GPU, 640px YOLO11n inference runs at sub-30 FPS, requiring configurable frame sampling (e.g., 5 FPS) for bounded-memory processing.
6. **Hypothetical Intervention Simulator:** Counterfactual speed/timing shifts rescale observed kinematics without modeling secondary behavioral adaptation or signal queue dynamics.
