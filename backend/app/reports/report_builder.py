from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def export_events_csv(events: Sequence[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "video_id",
        "video_name",
        "source_type",
        "peak_timestamp_sec",
        "role_a",
        "track_id_a",
        "role_b",
        "track_id_b",
        "conflict_zone_name",
        "min_ttc_sec",
        "t_cpa_sec",
        "pet_sec",
        "simultaneous_occupancy",
        "min_predicted_separation_m",
        "min_observed_distance_m",
        "risk_level",
        "confidence_score",
        "review_status",
        "explanation_text",
        "limitations_text",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            writer.writerow({k: ev.get(k, "") for k in fieldnames})
    return output_path


def build_safety_pdf_report(
    output_path: Path,
    title: str,
    summary: Dict[str, Any],
    events: Sequence[Dict[str, Any]],
    heatmap_image_path: Optional[Path] = None,
    source_filter: str = "all",
) -> Path:
    """Build a structured, factual road safety PDF report using ReportLab."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=title,
        author="DRISHTI Road Safety Intelligence",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B1739")
    teal = colors.HexColor("#0D9488")
    slate = colors.HexColor("#334155")
    light_bg = colors.HexColor("#F5F7FB")

    h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=navy, fontSize=18, spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=navy, fontSize=13, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["Normal"], textColor=slate, fontSize=9.5, leading=13.5, spaceAfter=5)
    note = ParagraphStyle("Note", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=8.5, leading=11.5)

    story: List[Any] = []
    story.append(Paragraph("DRISHTI — AI-Powered Near-Miss Detection &amp; Predictive Road Safety Intelligence", note))
    story.append(Paragraph(title, h1))
    story.append(
        Paragraph(
            f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Scope Filter: {source_filter} | Theme: Two-Wheeler Rider &amp; Pedestrian Safety",
            note,
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    # 1. Summary Metrics
    story.append(Paragraph("1. Executive Analytics Summary", h2))
    summary_rows = [
        ["Metric", "Measured Value", "Metric", "Measured Value"],
        [
            "Total Videos Analysed",
            str(summary.get("total_videos", 0)),
            "Potential Near-Miss Events",
            str(summary.get("total_events", 0)),
        ],
        [
            "Road Users Tracked",
            str(summary.get("total_tracks", 0)),
            "Critical Risk Events",
            str(summary.get("critical_events", 0)),
        ],
        [
            "Pedestrians Identified",
            str(summary.get("pedestrians", 0)),
            "Reviewer-Confirmed Events",
            str(summary.get("confirmed_events", 0)),
        ],
        [
            "Two-Wheelers Identified",
            str(summary.get("two_wheelers", 0)),
            "Near-Misses / 100 Eligible",
            str(summary.get("near_miss_rate_per_100", 0.0)),
        ],
    ]
    tbl = Table(summary_rows, colWidths=[4.3 * cm, 3.8 * cm, 4.3 * cm, 3.8 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 1), (-1, -1), light_bg),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)

    # 2. Methodology & Citations
    story.append(Paragraph("2. Surrogate Safety Methodology", h2))
    story.append(
        Paragraph(
            "DRISHTI extracts ground-contact trajectories via YOLO11n detection, geometric rider-vs-pedestrian "
            "disambiguation, and two-stage ByteTrack association. Where valid planar homography calibration exists, "
            "coordinates are projected into metric road space (metres) to compute Time-to-Collision (TTC) under a "
            "constant-velocity safety-envelope model and Post-Encroachment Time (PET) across shared conflict zones "
            "using actual frame timestamps. Uncalibrated videos withhold metric speeds, TTC, and PET.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Provisional severity thresholds follow Hyden (1987), Allen et al. (1978, TRR 667), Gettman &amp; Head (2003, "
            "FHWA-RD-03-050 SSAM), Johnsson et al. (2018, Transport Reviews), and Kathuria &amp; Vedagiri (2020). "
            "Scores indicate conflict severity only and must not be interpreted as calibrated crash probabilities.",
            note,
        )
    )

    # 3. Data Quality & Separation
    story.append(Paragraph("3. Data Quality &amp; Provenance", h2))
    dq = summary.get("data_quality") or {}
    story.append(
        Paragraph(
            f"Real Video Events: {summary.get('real_events', 0)} | Synthetic Demonstration Events: "
            f"{summary.get('synthetic_events', 0)} | Mean Detection Confidence: "
            f"{dq.get('mean_confidence', 'N/A')} | Calibrated Jobs: {dq.get('calibrated_jobs', 0)} / "
            f"{dq.get('completed_jobs', 0)}.",
            body,
        )
    )

    # Optional Heatmap Figure
    if heatmap_image_path and heatmap_image_path.exists():
        story.append(Paragraph("4. Spatial Conflict Heatmap", h2))
        story.append(RLImage(str(heatmap_image_path), width=15.5 * cm, height=8.7 * cm))
        story.append(Spacer(1, 0.25 * cm))

    # 5. Detected Near-Miss Evidence
    story.append(Paragraph("5. Detected Near-Miss Events &amp; Evidence", h2))
    if not events:
        story.append(Paragraph("No near-miss events matched the selected scope.", body))
    else:
        ev_rows = [["ID / Time", "Road Users", "TTC (s)", "PET (s)", "Risk", "Review", "Explanation"]]
        for ev in events[:18]:
            ev_rows.append(
                [
                    f"{ev.get('id', '')[:10]}\n@{ev.get('peak_timestamp_sec', 0):.1f}s",
                    f"{ev.get('role_a', '')} #{ev.get('track_id_a', '')}\nvs {ev.get('role_b', '')} #{ev.get('track_id_b', '')}",
                    f"{ev['min_ttc_sec']:.2f}" if ev.get("min_ttc_sec") is not None else "—",
                    "0.00 (Sim)" if ev.get("simultaneous_occupancy") else (f"{ev['pet_sec']:.2f}" if ev.get("pet_sec") is not None else "—"),
                    str(ev.get("risk_level", "")),
                    str(ev.get("review_status", "")),
                    str(ev.get("explanation_text", ""))[:135],
                ]
            )
        ev_tbl = Table(ev_rows, colWidths=[2.1 * cm, 3.0 * cm, 1.3 * cm, 1.5 * cm, 1.7 * cm, 1.8 * cm, 5.2 * cm])
        ev_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), teal),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ev_tbl)

        # Include up to 2 evidence snapshots with privacy masking
        shown = 0
        for ev in events:
            img_p = ev.get("evidence_image_path")
            if img_p and Path(img_p).exists():
                story.append(Spacer(1, 0.25 * cm))
                story.append(
                    Paragraph(
                        f"Evidence Frame — {ev['id']} ({ev['risk_level']} @ {ev['peak_timestamp_sec']:.2f}s)",
                        note,
                    )
                )
                story.append(RLImage(img_p, width=12.0 * cm, height=6.75 * cm))
                shown += 1
                if shown >= 2:
                    break

    # 6. Proposed Engineering Interventions & Limitations
    story.append(Paragraph("6. Engineering Recommendations &amp; Limitations", h2))
    story.append(
        Paragraph(
            "Targeted interventions include speed-calming approaching zebra crossings (e.g., raised pedestrian "
            "tables / rumble strips), Leading Pedestrian Intervals (LPI) at signalized junctions, physical "
            "bollard channelization separating two-wheeler filtering lanes from kerbside waiting areas, and "
            "high-visibility crosswalk markings.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Limitations: Monocular homography assumes a planar road surface and degrades on steep grades or "
            "distant horizons. Pretrained COCO YOLO11n weights may under-detect dense mixed-traffic two-wheelers "
            "in night/rain conditions without local fine-tuning. DRISHTI is a decision-support tool only.",
            note,
        )
    )

    doc.build(story)
    return output_path
