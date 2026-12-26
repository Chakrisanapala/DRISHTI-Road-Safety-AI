from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.calibration.homography import validate_and_compute_homography
from app.detection.detector import transcode_to_browser_mp4


# Canonical synthetic intersection camera calibration (1280x720 -> world metres [0..24] x [0..14])
# Perspective trapezoid on road plane:
# World (0, 0) -> bottom-left, (24, 0) -> bottom-right, (24, 14) -> top-right, (0, 14) -> top-left
CANONICAL_IMAGE_POINTS: List[List[float]] = [
    [160.0, 660.0],
    [1120.0, 660.0],
    [930.0, 260.0],
    [350.0, 260.0],
]
CANONICAL_WORLD_POINTS: List[List[float]] = [
    [0.0, 0.0],
    [24.0, 0.0],
    [24.0, 14.0],
    [0.0, 14.0],
]
CANONICAL_CROSSWALK_WORLD: List[List[float]] = [
    [10.5, 3.3],
    [13.5, 3.3],
    [13.5, 10.7],
    [10.5, 10.7],
]
CANONICAL_ROAD_WORLD: List[List[float]] = [
    [0.0, 3.0],
    [24.0, 3.0],
    [24.0, 11.0],
    [0.0, 11.0],
]


def _get_homography_pair() -> Tuple[np.ndarray, np.ndarray]:
    cal = validate_and_compute_homography(CANONICAL_IMAGE_POINTS, CANONICAL_WORLD_POINTS)
    assert cal.is_valid and cal.homography_matrix is not None
    H = np.asarray(cal.homography_matrix, dtype=np.float64)
    H_inv = np.linalg.inv(H)
    return H, H_inv


def _w2p(H_inv: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    pt = np.array([[[float(x), float(y)]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, H_inv)[0, 0]
    return float(out[0]), float(out[1])


def _bbox_for_world_object(H_inv: np.ndarray, wx: float, wy: float, obj_class: str) -> List[float]:
    u, v = _w2p(H_inv, wx, wy)
    # Perspective scale based on y_px (closer objects at bottom appear larger)
    scale = max(0.55, min(1.35, (v - 180.0) / 420.0 + 0.55))
    dims = {
        "pedestrian": (26.0 * scale, 64.0 * scale),
        "motorcycle": (56.0 * scale, 48.0 * scale),
        "motorcycle_rider": (30.0 * scale, 54.0 * scale),
        "car": (108.0 * scale, 62.0 * scale),
        "bus": (175.0 * scale, 96.0 * scale),
    }
    w_px, h_px = dims.get(obj_class, (40.0 * scale, 56.0 * scale))
    if obj_class == "motorcycle_rider":
        # Seated rider overlaps upper-to-middle motorcycle frame realistically
        mc_w, mc_h = dims["motorcycle"]
        return [
            round(u - 0.36 * mc_w, 2),
            round(v - 1.18 * mc_h, 2),
            round(u + 0.36 * mc_w, 2),
            round(v - 0.14 * mc_h, 2),
        ]
    return [
        round(u - 0.5 * w_px, 2),
        round(v - h_px, 2),
        round(u + 0.5 * w_px, 2),
        round(v, 2),
    ]


def _draw_road_background(H_inv: np.ndarray, width: int = 1280, height: int = 720) -> np.ndarray:
    canvas = np.full((height, width, 3), (225, 229, 235), dtype=np.uint8)
    # Sidewalks / grass verge
    cv2.rectangle(canvas, (0, 0), (width, 250), (195, 208, 198), -1)

    # Asphalt polygon
    road_pts = np.array([_w2p(H_inv, p[0], p[1]) for p in CANONICAL_ROAD_WORLD], dtype=np.int32)
    cv2.fillPoly(canvas, [road_pts], (66, 72, 82))

    # Curb lines
    cv2.polylines(canvas, [road_pts], True, (220, 224, 230), 2, cv2.LINE_AA)

    # Dashed lane center divider (y = 7.0 m)
    for x in np.arange(0.5, 23.5, 2.2):
        p1 = tuple(np.round(_w2p(H_inv, float(x), 7.0)).astype(int))
        p2 = tuple(np.round(_w2p(H_inv, float(x + 1.1), 7.0)).astype(int))
        cv2.line(canvas, p1, p2, (230, 230, 230), 2, cv2.LINE_AA)

    # Zebra crosswalk stripes inside [10.5..13.5] x [3.2..10.8]
    for y_stripe in np.arange(3.4, 10.6, 1.1):
        quad = np.array(
            [
                _w2p(H_inv, 10.7, float(y_stripe)),
                _w2p(H_inv, 13.3, float(y_stripe)),
                _w2p(H_inv, 13.3, float(y_stripe + 0.55)),
                _w2p(H_inv, 10.7, float(y_stripe + 0.55)),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [quad], (238, 240, 244))

    return canvas


def _draw_actor(frame: np.ndarray, bbox: Sequence_float, obj_class: str, label: str) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cx = (x1 + x2) // 2
    if obj_class == "pedestrian":
        # Draw pedestrian silhouette (legs, torso, head)
        cv2.rectangle(frame, (cx - 7, y1 + 16), (cx + 7, y2 - 12), (37, 99, 235), -1)
        cv2.circle(frame, (cx, y1 + 9), 7, (215, 185, 160), -1)
        cv2.line(frame, (cx - 4, y2 - 12), (cx - 6, y2), (30, 41, 59), 3)
        cv2.line(frame, (cx + 4, y2 - 12), (cx + 6, y2), (30, 41, 59), 3)
    elif obj_class == "motorcycle":
        # Draw motorcycle body & wheels
        cv2.circle(frame, (x1 + 10, y2 - 8), 8, (25, 25, 28), -1)
        cv2.circle(frame, (x2 - 10, y2 - 8), 8, (25, 25, 28), -1)
        cv2.rectangle(frame, (x1 + 8, y1 + 12), (x2 - 8, y2 - 10), (13, 148, 136), -1)
        # Rider helmet silhouette on mount
        cv2.rectangle(frame, (cx - 7, max(0, y1 - 14)), (cx + 7, y1 + 14), (30, 58, 138), -1)
        cv2.circle(frame, (cx, max(6, y1 - 20)), 7, (217, 119, 6), -1)
    elif obj_class == "motorcycle_rider":
        # Rider already drawn atop motorcycle; only draw subtle outline
        pass
    elif obj_class == "bus":
        cv2.rectangle(frame, (x1, y1), (x2, y2), (59, 130, 246), -1)
        cv2.rectangle(frame, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (29, 78, 216), 2)
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 116, 139), -1)
        cv2.rectangle(frame, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (51, 65, 85), 2)

    if obj_class != "motorcycle_rider":
        cv2.putText(
            frame,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def _linear_pos(p0: Tuple[float, float], p1: Tuple[float, float], t0: float, t1: float, t: float) -> Optional[Tuple[float, float]]:
    if t < t0 or t > t1:
        return None
    alpha = (t - t0) / max(1e-6, t1 - t0)
    return (p0[0] + alpha * (p1[0] - p0[0]), p0[1] + alpha * (p1[1] - p0[1]))


def _build_scenario_definitions() -> List[Dict[str, Any]]:
    """Define the 10 reproducible evaluation & demonstration scenarios."""
    return [
        {
            "name": "safe_pedestrian_crossing",
            "title": "01 - Safe Pedestrian Crossing (Generous Gap)",
            "duration_sec": 11.0,
            "expected_risk": "None",
            "expected_near_miss": False,
            "naive_baseline_flagged": False,
            "notes": "Pedestrian clears crosswalk well before motorcycle arrives (PET > 4.5 s).",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.91, "t0": 0.0, "t1": 3.5, "p0": (12.0, 2.2), "p1": (12.0, 11.8)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.90, "t0": 7.0, "t1": 10.8, "p0": (1.0, 6.2), "p1": (23.0, 6.2)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.88, "mount_id": 2},
            ],
        },
        {
            "name": "dangerous_motorcycle_pedestrian_crossing",
            "title": "02 - Dangerous Motorcycle-Pedestrian Crossing",
            "duration_sec": 8.0,
            "expected_risk": "Critical",
            "expected_near_miss": True,
            "naive_baseline_flagged": True,
            "notes": "High-speed motorcycle approaches occupied pedestrian crosswalk (TTC <= 1.0 s, simultaneous occupancy / low PET).",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.92, "t0": 0.0, "t1": 6.5, "p0": (12.0, 2.5), "p1": (12.0, 10.5)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.91, "t0": 0.5, "t1": 4.5, "p0": (1.0, 6.5), "p1": (22.0, 6.5)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.89, "mount_id": 2},
            ],
        },
        {
            "name": "two_road_users_moving_apart",
            "title": "03 - Two Road Users Moving Apart (Diverging)",
            "duration_sec": 6.0,
            "expected_risk": "None",
            "expected_near_miss": False,
            "naive_baseline_flagged": True,
            "notes": "Pedestrian and motorcycle start 1.6 m apart outside crosswalk and diverge; TTC undefined, baseline falsely alerts.",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.90, "t0": 0.0, "t1": 5.5, "p0": (8.2, 6.0), "p1": (4.0, 2.5)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.89, "t0": 0.0, "t1": 4.0, "p0": (9.8, 6.0), "p1": (23.0, 6.0)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.87, "mount_id": 2},
            ],
        },
        {
            "name": "parallel_movement",
            "title": "04 - Parallel Movement Along Corridor",
            "duration_sec": 7.0,
            "expected_risk": "None",
            "expected_near_miss": False,
            "naive_baseline_flagged": True,
            "notes": "Pedestrian walks on shoulder (y=2.4m) parallel to motorcycle in lane (y=4.4m); 2.0m lateral clearance.",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.91, "t0": 0.0, "t1": 6.8, "p0": (4.0, 2.4), "p1": (13.0, 2.4)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.90, "t0": 0.5, "t1": 4.5, "p0": (1.0, 4.4), "p1": (23.0, 4.4)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.88, "mount_id": 2},
            ],
        },
        {
            "name": "stationary_pedestrian",
            "title": "05 - Stationary Pedestrian Waiting Clear of Lane",
            "duration_sec": 6.0,
            "expected_risk": "None",
            "expected_near_miss": False,
            "naive_baseline_flagged": True,
            "notes": "Pedestrian stands stationary on kerbside at (12.0, 2.4m); motorcycle passes cleanly in lane at y=4.4m.",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.92, "t0": 0.0, "t1": 5.8, "p0": (12.0, 2.4), "p1": (12.0, 2.4)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.90, "t0": 0.4, "t1": 4.2, "p0": (1.0, 4.4), "p1": (23.0, 4.4)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.88, "mount_id": 2},
            ],
        },
        {
            "name": "simultaneous_conflict_zone_occupancy",
            "title": "06 - Simultaneous Conflict-Zone Occupancy",
            "duration_sec": 7.0,
            "expected_risk": "Critical",
            "expected_near_miss": True,
            "naive_baseline_flagged": True,
            "notes": "Motorcycle enters crosswalk conflict zone close behind pedestrian while both occupy crosswalk (PET = 0.0 s).",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.91, "t0": 0.0, "t1": 6.5, "p0": (12.0, 2.8), "p1": (12.0, 11.2)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.90, "t0": 0.5, "t1": 4.5, "p0": (2.0, 5.2), "p1": (22.0, 5.2)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.87, "mount_id": 2},
            ],
        },
        {
            "name": "temporary_tracking_loss",
            "title": "07 - Temporary Occlusion / Tracking Recovery",
            "duration_sec": 8.0,
            "expected_risk": "Critical",
            "expected_near_miss": True,
            "naive_baseline_flagged": True,
            "notes": "Motorcycle occluded for 0.8s (dropped detections during t=[1.6, 2.4]s) before crossing ahead of pedestrian.",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.91, "t0": 0.5, "t1": 7.0, "p0": (12.0, 3.0), "p1": (12.0, 10.5)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.89, "t0": 0.4, "t1": 4.4, "p0": (1.5, 6.2), "p1": (22.0, 6.2), "occlude": (1.6, 2.4)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.86, "mount_id": 2, "occlude": (1.6, 2.4)},
                {"id": 4, "raw_class": "bus", "label": "Bus", "conf": 0.85, "t0": 1.0, "t1": 4.5, "p0": (4.0, 4.3), "p1": (16.0, 4.3)},
            ],
        },
        {
            "name": "multiple_motorcycles_and_pedestrians",
            "title": "08 - Multi-Actor Mixed Urban Intersection",
            "duration_sec": 10.0,
            "expected_risk": "Critical",
            "expected_near_miss": True,
            "naive_baseline_flagged": True,
            "notes": "3 motorcycles + riders, 3 pedestrians, 1 car; includes 1 critical crossing conflict and safe background flow.",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.92, "t0": 0.5, "t1": 7.0, "p0": (11.5, 2.6), "p1": (11.5, 10.8)},
                {"id": 2, "raw_class": "person", "label": "P2", "conf": 0.90, "t0": 4.5, "t1": 9.8, "p0": (12.8, 11.0), "p1": (12.8, 3.0)},
                {"id": 3, "raw_class": "person", "label": "P3", "conf": 0.89, "t0": 0.0, "t1": 9.5, "p0": (3.0, 2.6), "p1": (9.0, 2.6)},
                {"id": 4, "raw_class": "motorcycle", "label": "M1", "conf": 0.91, "t0": 0.6, "t1": 4.4, "p0": (1.0, 6.4), "p1": (22.5, 6.4)},
                {"id": 5, "raw_class": "person", "label": "R1", "conf": 0.88, "mount_id": 4},
                {"id": 6, "raw_class": "motorcycle", "label": "M2", "conf": 0.90, "t0": 1.0, "t1": 5.5, "p0": (22.0, 8.8), "p1": (2.0, 8.8)},
                {"id": 7, "raw_class": "person", "label": "R2", "conf": 0.87, "mount_id": 6},
                {"id": 8, "raw_class": "motorcycle", "label": "M3", "conf": 0.88, "t0": 5.5, "t1": 9.5, "p0": (1.5, 5.2), "p1": (22.0, 5.2)},
                {"id": 9, "raw_class": "person", "label": "R3", "conf": 0.86, "mount_id": 8},
                {"id": 10, "raw_class": "car", "label": "Car1", "conf": 0.92, "t0": 4.5, "t1": 9.5, "p0": (22.5, 9.2), "p1": (1.5, 9.2)},
            ],
        },
        {
            "name": "low_confidence_observations",
            "title": "09 - Low-Confidence / Degraded Detections",
            "duration_sec": 7.0,
            "expected_risk": "Insufficient evidence",
            "expected_near_miss": False,
            "naive_baseline_flagged": True,
            "notes": "Low detector confidence (0.31-0.32 < 0.35 threshold) prevents escalating uncertain tracks to Critical.",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.32, "t0": 0.5, "t1": 6.5, "p0": (12.0, 2.8), "p1": (12.0, 10.2)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.31, "t0": 0.5, "t1": 4.5, "p0": (1.0, 6.4), "p1": (22.0, 6.4)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.31, "mount_id": 2},
            ],
        },
        {
            "name": "invalid_calibration",
            "title": "10 - Invalid Calibration Geometry (Uncalibrated Fallback)",
            "duration_sec": 6.0,
            "expected_risk": "Insufficient evidence",
            "expected_near_miss": False,
            "naive_baseline_flagged": False,
            "invalid_calibration": True,
            "notes": "Tests collinear calibration rejection and safe uncalibrated fallback without physical speed/TTC claims.",
            "actors": [
                {"id": 1, "raw_class": "person", "label": "P1", "conf": 0.91, "t0": 0.5, "t1": 5.5, "p0": (12.0, 2.8), "p1": (12.0, 10.0)},
                {"id": 2, "raw_class": "motorcycle", "label": "M1", "conf": 0.90, "t0": 0.5, "t1": 4.2, "p0": (1.5, 6.2), "p1": (22.0, 6.2)},
                {"id": 3, "raw_class": "person", "label": "Rider", "conf": 0.88, "mount_id": 2},
            ],
        },
    ]


def generate_synthetic_scenario_suite(output_dir: Path, fps: float = 10.0) -> List[Dict[str, Any]]:
    """
    Generate deterministic synthetic videos, ground-truth trajectory JSONs, and calibration files
    for all 10 required verification scenarios.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _, H_inv = _get_homography_pair()
    base_bg = _draw_road_background(H_inv, 1280, 720)
    crosswalk_px = [list(np.round(_w2p(H_inv, p[0], p[1]), 1)) for p in CANONICAL_CROSSWALK_WORLD]

    manifests: List[Dict[str, Any]] = []
    scenarios = _build_scenario_definitions()

    for sc in scenarios:
        name = sc["name"]
        duration = float(sc["duration_sec"])
        num_frames = int(round(duration * fps))
        raw_mp4 = output_dir / f"{name}_raw.mp4"
        final_mp4 = output_dir / f"{name}.mp4"
        truth_json = output_dir / f"{name}_truth.json"
        thumb_jpg = output_dir / f"{name}_thumb.jpg"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_mp4), fourcc, fps, (1280, 720))

        actor_lookup = {a["id"]: a for a in sc["actors"]}
        frames_truth: List[Dict[str, Any]] = []

        for fidx in range(num_frames):
            t = round(fidx / fps, 4)
            frame = base_bg.copy()
            frame_dets: List[Dict[str, Any]] = []

            for actor in sc["actors"]:
                if "mount_id" in actor:
                    mount = actor_lookup[actor["mount_id"]]
                    occ = actor.get("occlude")
                    if occ and occ[0] <= t <= occ[1]:
                        continue
                    pos = _linear_pos(mount["p0"], mount["p1"], mount["t0"], mount["t1"], t)
                    if pos is None:
                        continue
                    bbox = _bbox_for_world_object(H_inv, pos[0], pos[1], "motorcycle_rider")
                    frame_dets.append(
                        {
                            "actor_id": actor["id"],
                            "raw_class": "person",
                            "confidence": actor["conf"],
                            "bbox": bbox,
                            "world_xy": [round(pos[0], 4), round(pos[1], 4)],
                        }
                    )
                    continue

                occ = actor.get("occlude")
                pos = _linear_pos(actor["p0"], actor["p1"], actor["t0"], actor["t1"], t)
                if pos is None:
                    continue
                draw_cls = actor["raw_class"] if actor["raw_class"] != "person" else "pedestrian"
                bbox = _bbox_for_world_object(H_inv, pos[0], pos[1], draw_cls)
                _draw_actor(frame, bbox, draw_cls, actor["label"])
                if occ and occ[0] <= t <= occ[1]:
                    # Draw visual occlusion note, skip detector truth output during occlusion window
                    continue

                frame_dets.append(
                    {
                        "actor_id": actor["id"],
                        "raw_class": actor["raw_class"],
                        "confidence": actor["conf"],
                        "bbox": bbox,
                        "world_xy": [round(pos[0], 4), round(pos[1], 4)],
                    }
                )

            cv2.putText(
                frame,
                f"DRISHTI SYNTHETIC DEMO | {sc['name']} | t={t:.2f}s",
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (11, 23, 57),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            if fidx == max(1, num_frames // 3):
                cv2.imwrite(str(thumb_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

            frames_truth.append({"frame_idx": fidx, "timestamp_sec": t, "detections": frame_dets})

        writer.release()
        if not thumb_jpg.exists():
            cv2.imwrite(str(thumb_jpg), base_bg, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        if transcode_to_browser_mp4(raw_mp4, final_mp4):
            raw_mp4.unlink(missing_ok=True)
        else:
            raw_mp4.replace(final_mp4)

        manifest = {
            "scenario_name": name,
            "title": sc["title"],
            "source_type": "synthetic_demo",
            "duration_sec": duration,
            "fps": fps,
            "width": 1280,
            "height": 720,
            "expected_risk": sc["expected_risk"],
            "expected_near_miss": sc["expected_near_miss"],
            "naive_baseline_flagged": sc["naive_baseline_flagged"],
            "invalid_calibration": bool(sc.get("invalid_calibration", False)),
            "notes": sc["notes"],
            "calibration": {
                "image_points": CANONICAL_IMAGE_POINTS,
                "world_points": CANONICAL_WORLD_POINTS,
                "crosswalk_px": crosswalk_px,
                "crosswalk_world": CANONICAL_CROSSWALK_WORLD,
            },
            "frames": frames_truth,
        }
        truth_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifests.append(
            {
                "scenario_name": name,
                "title": sc["title"],
                "video_path": str(final_mp4),
                "truth_path": str(truth_json),
                "thumbnail_path": str(thumb_jpg),
                "expected_risk": sc["expected_risk"],
                "expected_near_miss": sc["expected_near_miss"],
                "naive_baseline_flagged": sc["naive_baseline_flagged"],
                "invalid_calibration": bool(sc.get("invalid_calibration", False)),
                "notes": sc["notes"],
            }
        )

    return manifests
