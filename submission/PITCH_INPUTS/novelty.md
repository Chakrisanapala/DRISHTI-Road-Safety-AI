# DRISHTI Core Innovations & Novelty

## 1. Rider-vs-Pedestrian Geometric Disambiguation with Uncertainty Flagging
Standard pretrained COCO detectors detect both pedestrians and motorcycle riders as generic `person` bounding boxes. Naive safety systems treat every `person` box as a pedestrian, causing false alarms against a rider's own motorcycle or adjacent riders. DRISHTI scores Intersection-over-Person (IoP), lateral center alignment, and vertical seating posture relative to nearby two-wheelers to classify `motorcycle_rider`, `cyclist`, `pedestrian`, or `ambiguous_person_rider`, preventing rider-mount self-conflicts and down-grading ambiguous detections to `Insufficient evidence` rather than false Critical alerts.

## 2. Physics-Gated Envelope TTC & Closest-Approach Separation
Instead of flagging raw Euclidean distance (`d <= 2.5 m`)—which falsely triggers on parallel corridor walking, diverging road users, and stationary kerbside pedestrians—DRISHTI computes:
- **Time-to-Closest-Approach (`t_CPA`)** and **Predicted Minimum Separation (`d_CPA`)**,
- **Actual Envelope TTC** (first contact of defined road-user safety radii $R_1 + R_2$) *only* when $t_{\text{CPA}} > 0$ and $d_{\text{CPA}} \le R_1 + R_2$,
- Explicit handling of zero relative velocity, negative collision times (diverging), parallel co-directional trajectories, and stationary pedestrians.

## 3. Timestamp-Interpolated PET & Simultaneous-Occupancy Detection
When frame sampling is reduced (e.g., 5 FPS for CPU efficiency) or videos have variable frame timing, constant-FPS assumptions skew gap estimates. DRISHTI linearly interpolates exact entry and exit timestamps across user-defined crosswalk polygons and automatically discovered swept-footprint overlaps, explicitly separating **simultaneous conflict-zone occupancy** (`PET = 0.0 s`) from sequential near-misses (`PET > 0`).

## 4. Strict Calibration, Provenance & Privacy Governance
- **Uncalibrated Safeguard:** Refuses to compute or display physical speeds, distances in metres, TTC, or PET without a validated 4+ point planar homography.
- **Real vs. Synthetic Separation:** Keeps synthetic benchmark demonstrations clearly separated from real camera analysis across database queries, API filters, UI views, and PDF reports.
- **Privacy-First Edge Design:** Runs locally on CPU with no facial recognition, no ANPR, and Gaussian blur masking on pedestrian head and vehicle plate regions in exported evidence.
