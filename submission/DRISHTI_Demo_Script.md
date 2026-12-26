# DRISHTI Two-Minute Demonstration Script

**Target Duration:** 1 minute 50 seconds (110 seconds, strictly under 2 minutes)  
**Presenter:** Sanapala Chakradhar  
**Theme:** Two-Wheeler Rider and Pedestrian Safety  

---

### [0:00 – 0:20] Act 1: The Road Safety Gap
*(Show Title Slide / Overview Dashboard + Real CC BY-SA 4.0 Traffic Clip)*

> "Every year in India, over 1.72 lakh lives are lost on the roads—and according to MoRTH 2023 data, two-wheeler riders and pedestrians alone make up 65.2% of all fatalities. Yet traffic authorities still rely on post-crash FIR records to locate danger zones. Dangerous near-misses go completely unrecorded until a fatal collision happens.  
> **DRISHTI** changes that—extracting predictive near-miss intelligence directly from existing CCTV footage on an ordinary CPU laptop."

---

### [0:20 – 0:50] Act 2A: Computer Vision, Calibration & Rider Disambiguation
*(Switch to Video Analysis & Calibration Studio)*

> "In **Video Analysis**, users upload MP4, AVI, MOV, or WEBM footage processed locally on CPU using YOLO11n and two-stage ByteTrack. Notice our geometric rider-association layer: it distinguishes exposed pedestrians from riders seated on motorcycles, preventing false self-conflicts.  
> In **Calibration Studio**, engineers select four or more ground-plane points in metres and draw crossing zones. Our validator rejects collinear or twisted geometry, and when a camera is uncalibrated—like this public Wikimedia Commons sample—DRISHTI explicitly locks metric speed, TTC, and PET instead of guessing numbers."

---

### [0:50 – 1:30] Act 2B: Near-Miss Explorer, Heatmap & Hypothetical Simulator
*(Show Annotated Dangerous Crossing, Near-Miss Explorer, Risk Heatmap & Intervention Simulator)*

> "On calibrated corridors, DRISHTI computes envelope-based Time-to-Collision and timestamp-interpolated Post-Encroachment Time across crosswalks and swept paths.  
> Clicking any flagged conflict in **Near-Miss Explorer** opens privacy-masked snapshots where pedestrian faces and vehicle plates are blurred, along with a short replay clip, trajectory scrubber, plain-English risk explanation, and human confirmation or false-positive logging.  
> Our **Risk Heatmap** separates high traffic volume from genuinely high exposure-normalized conflict rates per 100 observations. And in our experimental **Intervention Simulator**, engineers can test hypothetical speed-calming or leading pedestrian interval timing changes—explicitly labelled as counterfactual assumptions, never fabricated crash percentages."

---

### [1:30 – 1:55] Act 3: Measured Results, Limitations & Pilot Plan
*(Show Benchmark Comparison Chart, Limitations & Pilot Slide)*

> "Across our 10-scenario reproducible benchmark, DRISHTI achieved **1.00 precision and 1.00 recall** with zero false positives on parallel, diverging, or kerbside-stationary pedestrians—whereas a 2.5-metre distance baseline produced 4 false alarms and 0.50 precision. On CPU-only laptop hardware, YOLO11n processes sampled frames at ~6.9 FPS within ~400–500 MB RAM.  
> We transparently report our limitations: field F1 requires locally annotated CCTV and fine-tuning on Indian Driving Dataset two-wheelers. Next, we propose a 12-week, ₹1 lakh pilot across two municipal junctions leveraging existing CCTV.  
> **DRISHTI: Detect the danger before it becomes an accident.**"
