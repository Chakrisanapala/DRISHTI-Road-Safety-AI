# Feasibility & Itemised Cost Estimate (INR)

> **Disclosure:** All rupee amounts below are indicative planning estimates based on standard Indian hardware pricing and open-source software licensing — **not** verified vendor quotations.

## 1. Technical & Operational Feasibility
- **CPU-First Design:** Verified on standard laptop hardware (Intel Core i5-8350U, Intel UHD Graphics 620, 16 GB RAM, Windows 11, no discrete GPU).
- **Zero Cloud Dependency:** Processes CCTV recordings or streams locally at municipal traffic offices or Integrated Command and Control Centres (ICCCs), avoiding recurring cloud GPU/bandwidth fees and citizen video export privacy risks.
- **Existing Camera Compatibility:** Works with monocular MP4/AVI/MOV/WEBM exports from existing overhead/pole-mounted traffic cameras once 4+ flat ground-plane reference distances are measured.

## 2. Itemised Pilot Cost Estimate (2-Junction 12-Week Pilot)

| Category | Item Description | Basis | Estimated Cost (INR) |
| :--- | :--- | :--- | ---: |
| **Existing Infrastructure (Leveraged)** | Municipal traffic poles, power, and existing CCTV / NVR video feed | Reused from Smart City / Traffic Police | ₹0 (Existing) |
| **New Hardware** | Standard CPU Edge Workstation (Intel Core i5/i7, 16 GB RAM, SSD) | Estimate (1 unit for 2 feeds) | ₹45,000 |
| **New Hardware** | 2 TB Local Evidence & Video Archive Drive | Estimate | ₹6,500 |
| **New Hardware** | Field Survey Measuring Wheel / High-Vis Markers for 4-Point Calibration | Estimate | ₹3,500 |
| **Software Stack** | Python, FastAPI, OpenCV, SQLite, React, ReportLab | Open-source (MIT/Apache/BSD) | ₹0 |
| **Detection Weights** | Ultralytics YOLO11n (`yolo11n.pt`) | AGPL-3.0 (research/open-source; commercial license required if closed-source) | ₹0 (Open-source) |
| **Ongoing Maintenance (3 Months)** | Site calibration checks, human-in-the-loop review audit, local fine-tuning | Estimate (~₹15,000 / month × 3) | ₹45,000 |
| **Total Estimated Pilot Budget** | *Excluding optional pole/camera purchase if site lacks CCTV* | *Indicative Estimate* | **₹1,00,000** |

*(If a pilot site has no existing CCTV camera, add ~₹25,000–₹40,000 per weatherproof IP67 outdoor camera + pole mounting bracket as an optional capital item.)*
