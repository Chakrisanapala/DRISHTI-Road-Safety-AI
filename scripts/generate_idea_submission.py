"""
Generate DRISHTI_Idea_Submission.docx and DRISHTI_Idea_Submission.pdf covering all 8 mandatory
hackathon submission sections using verified MoRTH/WHO/SSM citations and measured benchmark outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]


def _load_benchmarks() -> dict:
    bp = ROOT / "results" / "benchmark.json"
    if not bp.exists():
        raise FileNotFoundError("results/benchmark.json not found. Run scripts/run_benchmark.py first.")
    return json.loads(bp.read_text(encoding="utf-8"))


def build_sections(bench: dict) -> list[tuple[str, list[str]]]:
    d_m = bench["drishti_vs_baseline"]["drishti"]
    b_m = bench["drishti_vs_baseline"]["distance_baseline_2_5m"]
    yolo = bench.get("real_sample_yolo_benchmark", {})
    pt_b = yolo.get("backends", {}).get("pytorch_cpu", {})
    ox_b = yolo.get("backends", {}).get("onnx_cpu", {})

    yolo_sentence = ""
    if yolo.get("available") and pt_b:
        yolo_sentence = (
            f" On a real public CC BY-SA 4.0 intersection clip ({yolo.get('video_file')}, {yolo.get('resolution')}), "
            f"CPU inference averaged {pt_b.get('mean_inference_ms')} ms/frame ({pt_b.get('effective_inference_fps')} FPS) "
            f"with PyTorch and {ox_b.get('mean_inference_ms')} ms/frame ({ox_b.get('effective_inference_fps')} FPS) "
            f"with ONNX Runtime, staying within {ox_b.get('peak_rss_mb', pt_b.get('peak_rss_mb'))} MB process RSS."
        )

    return [
        (
            "1. Theme",
            [
                "Selected Theme: Two-Wheeler Rider and Pedestrian Safety (IIT Madras Road Safety Innovation Challenge & Hackathon 2027).",
                "Project Title: DRISHTI — AI-Powered Near-Miss Detection and Predictive Road Safety Intelligence.",
                "Author: Sanapala Chakradhar, B.Tech Artificial Intelligence and Data Science, Amrita Vishwa Vidyapeetham, Nagercoil Campus (GitHub: https://github.com/Chakrisanapala).",
            ],
        ),
        (
            "2. Problem Definition",
            [
                "Indian road safety interventions remain predominantly reactive—relying on post-crash police First Information Reports (FIRs) and historical blackspot fatalities before engineering action is taken. According to the Ministry of Road Transport and Highways (MoRTH) 'Road Accidents in India – 2023' report, India recorded 4,80,583 road accidents, 1,72,890 fatalities, and 4,62,825 injuries in 2023.",
                "Two-wheeler riders accounted for the highest fatality share at 44.8%, while pedestrians constituted the second-largest vulnerable road user (VRU) group at 20.4% (together nearly two-thirds of all Indian road fatalities). Yet near-misses—dangerous close encounters at unsignalized crossings, mid-block gaps, and filtering corridors—go completely unrecorded in official crash databases, leaving municipal engineers blind to high-risk spots until fatal collisions accumulate.",
            ],
        ),
        (
            "3. Road Users and Place",
            [
                "Primary Road Users: Two-wheeler riders (motorcycles and scooters), cyclists, and pedestrians—specifically addressing non-lane-based mixed Indian urban traffic where motorized two-wheelers filter between vehicles and share conflict zones with crossing pedestrians.",
                "Target Deployment Places: Urban and semi-urban mid-block pedestrian crossings, unsignalized T-intersections, school/hospital zones, and high-footfall arterial junctions already monitored by municipal CCTV or portable roadside traffic cameras.",
            ],
        ),
        (
            "4. Proposed Solution",
            [
                "DRISHTI is an offline, CPU-first computer vision and surrogate safety analytics platform that extracts near-miss conflicts between pedestrians and two-wheelers from standard monocular traffic video without requiring GPU servers or cloud APIs.",
                "End-to-End Pipeline: (1) Streaming video ingestion (MP4/AVI/MOV/WEBM) with bounded memory and cooperative cancellation; (2) Lightweight YOLO11n detection (PyTorch CPU / ONNX Runtime) prioritizing pedestrians and two-wheelers; (3) Geometric rider-vs-pedestrian disambiguation with explicit uncertainty handling so mounted riders are never misclassified as exposed pedestrians; (4) Variable-dt two-stage ByteTrack multi-object tracking across temporary occlusions; (5) Interactive 4+ point planar homography Calibration Studio with degenerate geometry rejection and explicit uncalibrated fallback; (6) Surrogate Safety Engine computing envelope-based Time-to-Collision (TTC), Time-to-Closest-Approach (t_CPA), and timestamp-interpolated Post-Encroachment Time (PET) across crosswalks and swept footprints; and (7) An 8-module React analytics workstation with human-in-the-loop review, spatial exposure-normalized risk heatmaps, hypothetical intervention simulator, and automated ReportLab PDF / CSV reporting.",
            ],
        ),
        (
            "5. Novelty",
            [
                "1. Rider-Pedestrian Disambiguation with Uncertainty Flagging: Standard YOLO detectors output generic 'person' boxes, causing naive trackers to generate false conflicts between a rider and their own motorcycle or adjacent pedestrians. DRISHTI fuses Intersection-over-Person (IoP), lateral alignment, and vertical posture scoring to classify 'motorcycle_rider', 'pedestrian', or 'ambiguous_person_rider' before safety pairing.",
                "2. Physics-Gated Envelope TTC & Simultaneous-Occupancy PET: Instead of naive pixel/Euclidean distance thresholds—which trigger false positives on parallel corridor walking, diverging trajectories, or stationary kerbside pedestrians—DRISHTI separates t_CPA from true envelope TTC, handles zero relative velocity and negative collision times, and interpolates exact entry/exit timestamps across conflict zones.",
                "3. Strict Provenance & Uncertainty Governance: Uncalibrated cameras explicitly withhold metric speeds, TTC, and PET; synthetic benchmark data is strictly separated from real camera analysis; provisional thresholds are configurable and never misrepresented as calibrated crash probabilities; and exported evidence blurs pedestrian faces and vehicle plates locally.",
            ],
        ),
        (
            "6. Road Safety Impact",
            [
                "Proactive Blackspot Identification: Enables traffic authorities, Smart City Integrated Command and Control Centres (ICCC), and road safety auditors to quantify conflict rates per 100 eligible interactions and separate high-volume safe junctions from genuinely hazardous conflict hotspots using exposure-normalized heatmaps.",
                "Decision-Support Intervention Exploration: Allows traffic engineers to test hypothetical speed-calming, leading pedestrian interval (LPI), and crosswalk relocation trade-offs before physical civil works, prioritizing vulnerable road user protection without automated signal control or punitive enforcement.",
            ],
        ),
        (
            "7. Evidence",
            [
                f"Controlled 10-Scenario Benchmark (Synthetic Ground Truth): Across 10 reproducible edge-case and conflict scenarios (including dangerous crossing, simultaneous occupancy, temporary occlusion, parallel movement, diverging users, stationary kerbside pedestrian, multi-actor intersection, low confidence, and degenerate calibration), DRISHTI achieved Precision = {d_m['precision']}, Recall = {d_m['recall']}, F1 = {d_m['f1']} (TP={d_m['tp']}, FP={d_m['fp']}, FN={d_m['fn']}, TN={d_m['tn']}), outperforming a 2.5 m distance baseline (Precision = {b_m['precision']}, Recall = {b_m['recall']}, F1 = {b_m['f1']}, FP={b_m['fp']}).",
                "Real Video & Automated Verification: All unit and integration tests passed via pytest (exit code 0)." + yolo_sentence + " All thresholds are explicitly provisional and field F1 validation on locally annotated Indian CCTV footage remains future pilot work.",
                "Authoritative Literature Grounding: MoRTH 'Road Accidents in India – 2023' (4,80,583 accidents; 1,72,890 deaths; 44.8% two-wheelers; 20.4% pedestrians); WHO Global Status Report on Road Safety 2023 (53% global VRU fatalities); Allen, Shin & Cooper (1978, TRR 667); Hyden (1987); Gettman & Head (2003, FHWA-RD-03-050 SSAM); Johnsson, Laureshyn & De Ceunynck (2018, Transport Reviews); Kathuria & Vedagiri (2020).",
            ],
        ),
        (
            "8. Feasibility, Pilot Plan & Cost Estimate (INR)",
            [
                "Technical & Privacy Feasibility: Designed specifically for CPU-only Windows/Linux municipal workstations (verified on Intel Core i5 / Intel UHD 620 / 16 GB RAM with no discrete GPU). Local execution eliminates cloud bandwidth fees and preserves citizen privacy (no facial recognition, no ANPR, local evidence blurring).",
                "3-Phase Pilot Plan (12 Weeks, 2 Urban Junctions in Collaboration with Local Traffic Police / Municipality): Weeks 1–3: Site selection, existing CCTV feed extraction or pole-mounted camera placement, 4-point ground survey & homography calibration; Weeks 4–8: Baseline video ingestion (2 hours peak + off-peak/day), human-in-the-loop review calibration, and fine-tuning on Indian mixed-traffic two-wheeler/auto-rickshaw classes (IDD); Weeks 9–12: Hotspot audit report delivery, low-cost engineering countermeasures (zebra visibility, speed tables, bollard refuge), and post-intervention conflict comparison.",
                "Itemised Cost Estimate in Indian Rupees (Estimates Only — Not Verified Vendor Quotations): (A) Existing Infrastructure Leveraged: Municipal CCTV poles, power, and NVR feed (INR 0 incremental if reusing existing Smart City cameras). (B) New Hardware (per 2-junction pilot edge workstation): Refurbished/standard Intel i5/16 GB RAM edge PC or mini-server (INR 45,000 estimate) + 2 TB local archive HDD (INR 6,500 estimate) + optional tripod/survey measuring tape for calibration (INR 3,500 estimate) = INR 55,000. (C) Software Costs: Core stack (Python, FastAPI, OpenCV, React, SQLite) is open-source (INR 0 licensing; note Ultralytics YOLO11n carries AGPL-3.0 unless a commercial license is procured or Apache/MIT detector weights are substituted). (D) Ongoing Maintenance & Field Audit (3-month pilot): Annotation review, threshold tuning, and site calibration checks (~INR 15,000/month = INR 45,000 estimate). Total Estimated Pilot Outlay: ~INR 1,00,000 (excluding optional municipal camera installation if none exists).",
            ],
        ),
    ]


def write_docx(sections: list[tuple[str, list[str]]], out_path: Path) -> None:
    doc = Document()
    title_p = doc.add_heading("DRISHTI — Official Hackathon Idea Submission", level=0)
    title_p.runs[0].font.color.rgb = RGBColor(11, 23, 57)

    sub = doc.add_paragraph("AI-Powered Near-Miss Detection and Predictive Road Safety Intelligence")
    sub.runs[0].bold = True
    sub.runs[0].font.size = Pt(12)
    sub.runs[0].font.color.rgb = RGBColor(13, 148, 136)

    for heading, paras in sections:
        h = doc.add_heading(heading, level=1)
        h.runs[0].font.color.rgb = RGBColor(11, 23, 57)
        for text in paras:
            p = doc.add_paragraph(text)
            p.paragraph_format.space_after = Pt(5)

    chart = ROOT / "submission" / "PITCH_INPUTS" / "benchmark_charts" / "baseline_comparison.png"
    if chart.exists():
        doc.add_heading("Measured Benchmark Comparison", level=2)
        doc.add_picture(str(chart), width=Inches(5.8))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def write_pdf(sections: list[tuple[str, list[str]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="DRISHTI Idea Submission",
        author="Sanapala Chakradhar",
    )
    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B1739")
    teal = colors.HexColor("#0D9488")
    slate = colors.HexColor("#1E293B")

    h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=navy, fontSize=16, spaceAfter=4)
    sub = ParagraphStyle("Sub", parent=styles["Normal"], textColor=teal, fontSize=11, spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=navy, fontSize=12, spaceBefore=9, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], textColor=slate, fontSize=9.3, leading=13.2, spaceAfter=4)

    story = [
        Paragraph("DRISHTI — IIT Madras Road Safety Innovation Challenge &amp; Hackathon 2027", h1),
        Paragraph("AI-Powered Near-Miss Detection and Predictive Road Safety Intelligence", sub),
    ]
    for heading, paras in sections:
        story.append(Paragraph(heading, h2))
        for text in paras:
            safe_txt = text.replace("&", "&amp;")
            story.append(Paragraph(safe_txt, body))

    # Add Cost Table summary
    story.append(Spacer(1, 0.25 * cm))
    cost_rows = [
        ["Cost Category", "Line Item (Estimate Only)", "Estimated Cost (INR)"],
        ["Existing Infra", "Municipal CCTV camera feed & pole (reused)", "0 (Existing)"],
        ["New Hardware", "CPU Edge PC (i5, 16GB), 2TB Storage, Survey Tape", "55,000"],
        ["Software Stack", "FastAPI, React, OpenCV, SQLite (YOLO11n AGPL-3.0)", "0 (Open-Source)"],
        ["Maintenance", "3-Month Pilot Audit, Calibration & Review (~15k/mo)", "45,000"],
        ["Total Pilot Est.", "2-Junction 12-Week Evaluation Pilot", "1,00,000"],
    ]
    tbl = Table(cost_rows, colWidths=[3.2 * cm, 9.4 * cm, 3.6 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)

    chart = ROOT / "submission" / "PITCH_INPUTS" / "benchmark_charts" / "baseline_comparison.png"
    if chart.exists():
        story.append(Spacer(1, 0.3 * cm))
        story.append(RLImage(str(chart), width=14.0 * cm, height=7.8 * cm))

    doc.build(story)


def main() -> None:
    bench = _load_benchmarks()
    sections = build_sections(bench)
    write_docx(sections, ROOT / "submission" / "DRISHTI_Idea_Submission.docx")
    write_pdf(sections, ROOT / "submission" / "DRISHTI_Idea_Submission.pdf")
    print("Generated submission/DRISHTI_Idea_Submission.docx and .pdf")


if __name__ == "__main__":
    main()
