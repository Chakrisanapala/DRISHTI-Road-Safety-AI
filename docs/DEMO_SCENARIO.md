# DRISHTI Demonstration Scenario Specification

## Primary Live Demonstration Scenarios

### Scenario A — Calibrated Critical Motorcycle–Pedestrian Conflict (`02 - Dangerous Motorcycle-Pedestrian Crossing`)
- **Camera Geometry:** 1280x720 synthetic intersection calibrated over a `24 m x 14 m` ground plane with defined `Primary Zebra Crosswalk` (`[10.5..13.5] x [2.5..11.5]` m).
- **Actors:**
  - `Pedestrian P01` crossing crosswalk northward (`12.0, 2.5 -> 12.0, 10.5` m)
  - `Motorcycle M02` + `Rider` (correctly disambiguated as `motorcycle_rider`, never paired as a pedestrian conflict against `M02`) approaching along `y = 6.5` m
- **Observed Surrogate Safety Outputs:** Critical risk level triggered by envelope collision course (`TTC <= 1.0 s`) and/or crosswalk conflict occupancy, complete with privacy-masked peak frame, trajectory replay, and natural-language explanation.

### Scenario B — Real Public Footage (`queens_crosswalk_sample.mp4`, Wikimedia Commons CC BY-SA 4.0)
- **Purpose:** Demonstrates real CPU YOLO11n inference, ByteTrack tracking, and **explicit Uncalibrated Mode** (`is_calibrated_run = False`), confirming that DRISHTI visualizes tracks and image proximity while strictly withholding unverified physical speeds, TTC, and PET.

### Scenario C — False-Positive Resilience (`04 - Parallel Movement` & `03 - Diverging`)
- **Purpose:** Demonstrates why naive distance baselines (`d <= 2.5 m`) generate false alarms on safe parallel shoulder walking and diverging users, whereas DRISHTI's physics-gated TTC/PET engine yields zero false positives.
