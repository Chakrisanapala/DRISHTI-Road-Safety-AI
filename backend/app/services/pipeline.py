from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import psutil

from app.analytics.heatmap import render_heatmap_overlay
from app.core.config import get_settings
from app.core.database import session_scope
from app.detection.detector import YOLODetector, transcode_to_browser_mp4
from app.detection.rider_association import RawDetection, disambiguate_riders
from app.models.entities import (
    AnalysisJob,
    CalibrationProfile,
    ConflictZone,
    NearMissEvent,
    TrackedObject,
    TrajectoryPoint,
    Video,
)
from app.safety.engine import (
    DetectedEvent,
    EnrichedTrack,
    analyze_safety_interactions,
    enrich_tracks_with_kinematics,
)
from app.services.settings_service import get_risk_thresholds
from app.tracking.bytetrack import ByteTracker


_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drishti-cv")

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "pedestrian": (235, 99, 37),       # Blue
    "motorcycle": (136, 148, 13),      # Teal
    "motorcycle_rider": (136, 148, 13),
    "bicycle": (16, 185, 129),         # Emerald
    "cyclist": (16, 185, 129),
    "ambiguous_person_rider": (6, 119, 217),  # Amber
    "car": (139, 116, 100),            # Slate
    "bus": (168, 85, 247),
    "truck": (115, 115, 115),
}


def submit_analysis_job(job_id: str) -> None:
    _EXECUTOR.submit(run_analysis_job, job_id)


def _apply_privacy_mask(
    frame: np.ndarray,
    boxes: Sequence[Tuple[List[float], str]],
) -> np.ndarray:
    """
    Blur upper head/face regions for pedestrians/riders and lower plate regions for vehicles
    on exported evidence images and video clips.
    """
    masked = frame.copy()
    h_img, w_img = masked.shape[:2]
    for bbox, sem_cls in boxes:
        x1 = max(0, int(round(bbox[0])))
        y1 = max(0, int(round(bbox[1])))
        x2 = min(w_img, int(round(bbox[2])))
        y2 = min(h_img, int(round(bbox[3])))
        bw = x2 - x1
        bh = y2 - y1
        if bw < 8 or bh < 10:
            continue

        if sem_cls in {"pedestrian", "motorcycle_rider", "cyclist", "ambiguous_person_rider"}:
            ry2 = min(y2, y1 + max(6, int(0.28 * bh)))
            roi = masked[y1:ry2, x1:x2]
            if roi.size > 0:
                k = max(9, (min(bw, ry2 - y1) // 2) | 1)
                masked[y1:ry2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        elif sem_cls in {"motorcycle", "car", "bus", "truck"}:
            ry1 = max(y1, y2 - max(6, int(0.26 * bh)))
            roi = masked[ry1:y2, x1:x2]
            if roi.size > 0:
                k = max(9, (min(bw, y2 - ry1) // 2) | 1)
                masked[ry1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return masked


def _draw_annotations_on_frame(
    frame: np.ndarray,
    frame_idx: int,
    timestamp_sec: float,
    frame_tracks: Sequence[Dict[str, Any]],
    trail_lookup: Dict[int, List[Tuple[int, int]]],
    active_events: Sequence[DetectedEvent],
    conflict_zones: Sequence[Dict[str, Any]],
    is_calibrated: bool,
) -> np.ndarray:
    canvas = frame.copy()

    # Conflict zone polygons
    for cz in conflict_zones:
        poly = np.round(np.asarray(cz.get("polygon_px") or [], dtype=np.float64)).astype(np.int32)
        if len(poly) >= 3:
            cv2.polylines(canvas, [poly], True, (136, 148, 13), 2, cv2.LINE_AA)

    alert_tracks = {ev.track_id_a for ev in active_events} | {ev.track_id_b for ev in active_events}

    # Trajectory tails and bounding boxes
    for item in frame_tracks:
        tid = int(item["track_id"])
        sem_cls = str(item["semantic_class"])
        bbox = item["bbox"]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        is_alert = tid in alert_tracks
        color = (38, 38, 220) if is_alert else CLASS_COLORS_BGR.get(sem_cls, (37, 99, 235))

        pts = trail_lookup.get(tid, [])
        if len(pts) >= 2:
            for k in range(1, len(pts)):
                cv2.line(canvas, pts[k - 1], pts[k], color, 2, cv2.LINE_AA)

        thickness = 3 if is_alert else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        gu = int(round(item["ground_u"]))
        gv = int(round(item["ground_v"]))
        cv2.circle(canvas, (gu, gv), 4, color, -1, cv2.LINE_AA)

        spd = item.get("speed_mps")
        spd_txt = f" {spd * 3.6:.1f}km/h" if (is_calibrated and spd is not None) else ""
        pred_tag = " [OCC]" if item.get("is_predicted") else ""
        label = f"#{tid} {sem_cls} ({item['confidence']:.2f}){spd_txt}{pred_tag}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, ty - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Active conflict indicator lines & banner
    for ev in active_events:
        pts_map = {int(t["track_id"]): t for t in frame_tracks}
        if ev.track_id_a in pts_map and ev.track_id_b in pts_map:
            ta, tb = pts_map[ev.track_id_a], pts_map[ev.track_id_b]
            p1 = (int(round(ta["ground_u"])), int(round(ta["ground_v"])))
            p2 = (int(round(tb["ground_u"])), int(round(tb["ground_v"])))
            line_col = (38, 38, 220) if ev.risk_level == "Critical" else (6, 119, 217)
            cv2.line(canvas, p1, p2, line_col, 2, cv2.LINE_AA)

    cal_label = "CALIBRATED METRIC MODE" if is_calibrated else "UNCALIBRATED PIXEL MODE"
    banner_col = (11, 23, 57) if is_calibrated else (6, 119, 217)
    cv2.rectangle(canvas, (12, 10), (470, 42), banner_col, -1)
    cv2.putText(
        canvas,
        f"DRISHTI | {cal_label} | t={timestamp_sec:.2f}s",
        (20, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if active_events:
        top_ev = active_events[0]
        ttc_txt = f"TTC={top_ev.min_ttc_sec:.2f}s" if top_ev.min_ttc_sec is not None else ""
        pet_txt = "PET=0.0s(Sim)" if top_ev.simultaneous_occupancy else (f"PET={top_ev.pet_sec:.2f}s" if top_ev.pet_sec is not None else "")
        alert_txt = f"CONFLICT [{top_ev.risk_level}]: #{top_ev.track_id_a} vs #{top_ev.track_id_b} {ttc_txt} {pet_txt}".strip()
        cv2.rectangle(canvas, (12, 48), (min(canvas.shape[1] - 12, 680), 80), (38, 38, 220), -1)
        cv2.putText(
            canvas,
            alert_txt,
            (20, 69),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def run_analysis_job(job_id: str) -> None:
    """Execute end-to-end streaming video CV, tracking, safety evaluation, and artifact export."""
    settings = get_settings()
    proc = psutil.Process()
    t_start = time.perf_counter()
    peak_mem_mb = proc.memory_info().rss / (1024 * 1024)

    with session_scope() as db:
        job = db.get(AnalysisJob, job_id)
        if not job:
            return
        video = db.get(Video, job.video_id)
        if not video:
            job.status = "failed"
            job.error_message = "Associated video record not found."
            return

        thresholds = get_risk_thresholds(db)
        cal_profile: Optional[CalibrationProfile] = None
        if job.calibration_profile_id:
            cal_profile = db.get(CalibrationProfile, job.calibration_profile_id)
        elif video.calibration_profile_id:
            cal_profile = db.get(CalibrationProfile, video.calibration_profile_id)

        homography_matrix: Optional[List[List[float]]] = None
        is_calibrated = False
        conflict_zones_world: List[Tuple[str, str, List[List[float]]]] = []
        conflict_zones_px: List[Dict[str, Any]] = []

        if cal_profile and cal_profile.is_valid and cal_profile.homography_matrix_json:
            homography_matrix = json.loads(cal_profile.homography_matrix_json)
            is_calibrated = True
            for cz in cal_profile.conflict_zones:
                poly_px = json.loads(cz.polygon_px_json)
                poly_world = json.loads(cz.polygon_world_json) if cz.polygon_world_json else []
                conflict_zones_px.append({"id": cz.id, "name": cz.name, "polygon_px": poly_px})
                if poly_world:
                    conflict_zones_world.append((cz.id, cz.name, poly_world))
        else:
            # Also load any standalone conflict zones linked to this video for pixel visualization
            zones = db.query(ConflictZone).filter(ConflictZone.video_id == video.id).all()
            for cz in zones:
                conflict_zones_px.append(
                    {"id": cz.id, "name": cz.name, "polygon_px": json.loads(cz.polygon_px_json)}
                )

        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        job.is_calibrated_run = is_calibrated
        if job.detection_mode == "auto":
            if video.source_type == "synthetic_demo" and video.ground_truth_path and Path(video.ground_truth_path).exists():
                job.detection_mode = "synthetic_truth"
            else:
                job.detection_mode = "yolo"

        job_snapshot = {
            "video_path": video.file_path,
            "truth_path": video.ground_truth_path,
            "video_id": video.id,
            "source_type": video.source_type,
            "fps": video.fps,
            "width": video.width,
            "height": video.height,
            "frame_count": video.frame_count,
            "conf": job.confidence_threshold,
            "sample_fps": job.sample_fps,
            "inference_width": job.inference_width,
            "use_onnx": job.use_onnx,
            "detection_mode": job.detection_mode,
        }

    try:
        video_path = Path(job_snapshot["video_path"])
        native_fps = max(1.0, float(job_snapshot["fps"]))
        sample_fps = min(native_fps, max(0.5, float(job_snapshot["sample_fps"])))
        step = max(1, int(round(native_fps / sample_fps)))
        total_frames = max(1, int(job_snapshot["frame_count"]))
        est_sampled = max(1, total_frames // step)

        with session_scope() as db:
            j = db.get(AnalysisJob, job_id)
            if j:
                j.total_sampled_frames = est_sampled

        truth_frames_map: Dict[int, List[RawDetection]] = {}
        if job_snapshot["detection_mode"] == "synthetic_truth" and job_snapshot["truth_path"]:
            manifest = json.loads(Path(job_snapshot["truth_path"]).read_text(encoding="utf-8"))
            for fr in manifest.get("frames", []):
                fidx = int(fr["frame_idx"])
                truth_frames_map[fidx] = [
                    RawDetection(
                        class_id=0 if d["raw_class"] == "person" else 3,
                        raw_class=str(d["raw_class"]),
                        confidence=float(d["confidence"]),
                        bbox=[float(v) for v in d["bbox"]],
                    )
                    for d in fr.get("detections", [])
                ]

        detector = YOLODetector(
            use_onnx=bool(job_snapshot["use_onnx"]),
            inference_width=int(job_snapshot["inference_width"]),
        ) if job_snapshot["detection_mode"] == "yolo" else None

        tracker = ByteTracker(
            high_thresh=max(0.30, float(job_snapshot["conf"])),
            low_thresh=0.14,
            max_lost_seconds=1.8,
            min_hits=2,
        )

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file {video_path}")

        sampled_count = 0
        frame_idx = 0
        first_frame_bgr: Optional[np.ndarray] = None
        last_msec = -1.0
        det_idx_to_track_id_per_frame: List[Dict[int, int]] = []
        frame_timestamps: Dict[int, float] = {}

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if first_frame_bgr is None:
                    first_frame_bgr = frame.copy()

                if frame_idx % step != 0:
                    frame_idx += 1
                    continue

                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_msec > last_msec and pos_msec >= 0.0:
                    timestamp_sec = round(pos_msec / 1000.0, 4)
                    last_msec = pos_msec
                else:
                    timestamp_sec = round(frame_idx / native_fps, 4)
                frame_timestamps[frame_idx] = timestamp_sec

                # Cooperative cancellation check every sampled frame
                if sampled_count % 3 == 0:
                    with session_scope() as db:
                        j = db.get(AnalysisJob, job_id)
                        if j and j.cancel_requested:
                            j.status = "cancelled"
                            j.completed_at = datetime.now(timezone.utc)
                            return

                if detector is not None:
                    raw_dets, _backend = detector.detect_frame(frame, conf_threshold=float(job_snapshot["conf"]))
                else:
                    # Match closest truth frame index if sampled
                    if frame_idx in truth_frames_map:
                        raw_dets = truth_frames_map[frame_idx]
                    elif truth_frames_map:
                        nearest_k = min(truth_frames_map.keys(), key=lambda k: abs(k - frame_idx))
                        raw_dets = truth_frames_map[nearest_k]
                    else:
                        raw_dets = []

                disambiguated = disambiguate_riders(raw_dets)
                tracker.update(disambiguated, frame_idx=frame_idx, timestamp_sec=timestamp_sec)

                sampled_count += 1
                peak_mem_mb = max(peak_mem_mb, proc.memory_info().rss / (1024 * 1024))

                if sampled_count % 4 == 0 or sampled_count == 1:
                    pct = min(72.0, round((frame_idx / total_frames) * 72.0, 1))
                    with session_scope() as db:
                        j = db.get(AnalysisJob, job_id)
                        if j:
                            j.processed_frames = sampled_count
                            j.progress_pct = pct

                frame_idx += 1
        finally:
            cap.release()

        final_tracks = tracker.finalize()

        # Map raw vehicle detection indices to resolved vehicle track_ids using latest observation match
        # Link motorcycle_rider -> associated motorcycle track when co-located
        raw_track_dicts: List[Dict[str, Any]] = []
        for st in final_tracks:
            raw_track_dicts.append(
                {
                    "track_id": st.track_id,
                    "semantic_class": st.semantic_class,
                    "raw_class": st.raw_class,
                    "uncertainty_flag": any(obs.uncertainty_flag for obs in st.history),
                    "associated_vehicle_track_id": None,
                    "points": [
                        {
                            "frame_idx": obs.frame_idx,
                            "timestamp_sec": obs.timestamp_sec,
                            "bbox": obs.bbox,
                            "ground_u": obs.ground_u,
                            "ground_v": obs.ground_v,
                            "confidence": obs.confidence,
                            "rider_association_score": obs.rider_association_score,
                            "is_predicted": obs.is_predicted,
                        }
                        for obs in st.history
                    ],
                }
            )

        # Resolve rider -> mount track_id association at track level
        rider_tracks = [t for t in raw_track_dicts if t["semantic_class"] in ("motorcycle_rider", "cyclist")]
        mount_tracks = [t for t in raw_track_dicts if t["semantic_class"] in ("motorcycle", "bicycle")]
        for r_trk in rider_tracks:
            r_map = {p["frame_idx"]: p for p in r_trk["points"]}
            best_mount_id = None
            best_dist = 1e9
            for m_trk in mount_tracks:
                m_map = {p["frame_idx"]: p for p in m_trk["points"]}
                shared = set(r_map.keys()) & set(m_map.keys())
                if not shared:
                    continue
                med_d = float(
                    np.median(
                        [
                            np.hypot(
                                r_map[f]["ground_u"] - m_map[f]["ground_u"],
                                r_map[f]["ground_v"] - m_map[f]["ground_v"],
                            )
                            for f in shared
                        ]
                    )
                )
                if med_d < 70.0 and med_d < best_dist:
                    best_dist = med_d
                    best_mount_id = m_trk["track_id"]
            r_trk["associated_vehicle_track_id"] = best_mount_id

        enriched_tracks = enrich_tracks_with_kinematics(raw_track_dicts, homography_matrix)
        safety_out = analyze_safety_interactions(
            enriched_tracks,
            is_calibrated=is_calibrated,
            conflict_zones=conflict_zones_world,
            thresholds=thresholds,
        )

        # Build frame lookup for streaming annotated video + evidence snapshots/clips
        job_out_dir = settings.outputs_dir / job_id
        job_out_dir.mkdir(parents=True, exist_ok=True)

        frame_render_map: Dict[int, List[Dict[str, Any]]] = {}
        for et in safety_out.tracks:
            for pt in et.points:
                frame_render_map.setdefault(pt.frame_idx, []).append(
                    {
                        "track_id": et.track_id,
                        "semantic_class": et.semantic_class,
                        "bbox": pt.bbox,
                        "ground_u": pt.ground_u,
                        "ground_v": pt.ground_v,
                        "speed_mps": pt.speed_mps,
                        "confidence": pt.confidence,
                        "is_predicted": pt.is_predicted,
                    }
                )

        # Interpolate/hold sampled annotations across intermediate native frames for smooth video playback
        sampled_keys = sorted(frame_render_map.keys()) if frame_render_map else sorted(frame_timestamps.keys())
        raw_annot_path = job_out_dir / "annotated_raw.mp4"
        final_annot_path = job_out_dir / "annotated.mp4"

        out_w, out_h = int(job_snapshot["width"]), int(job_snapshot["height"])
        writer = cv2.VideoWriter(
            str(raw_annot_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            native_fps,
            (out_w, out_h),
        )

        # Prepare evidence clip writers for up to top 8 events
        event_ids = [f"evt_{uuid.uuid4().hex[:10]}" for _ in safety_out.events]
        clip_writers: Dict[str, Tuple[cv2.VideoWriter, Path, Path, float, float]] = {}
        for ev_id, ev in zip(event_ids[:8], safety_out.events[:8]):
            c_raw = job_out_dir / f"{ev_id}_raw.mp4"
            c_fin = job_out_dir / f"{ev_id}.mp4"
            cw = cv2.VideoWriter(str(c_raw), cv2.VideoWriter_fourcc(*"mp4v"), native_fps, (out_w, out_h))
            clip_writers[ev_id] = (cw, c_raw, c_fin, max(0.0, ev.start_timestamp_sec - 1.0), ev.end_timestamp_sec + 1.0)

        saved_event_images: Dict[str, str] = {}
        trail_lookup: Dict[int, List[Tuple[int, int]]] = {}
        latest_sample_idx = -1
        last_sample_items: List[Dict[str, Any]] = []

        cap2 = cv2.VideoCapture(str(video_path))
        f_idx2 = 0
        try:
            while True:
                ret, frame2 = cap2.read()
                if not ret or frame2 is None:
                    break
                t2 = round(f_idx2 / native_fps, 4)
                if f_idx2 in frame_render_map:
                    last_sample_items = frame_render_map[f_idx2]
                    latest_sample_idx = f_idx2
                    for it in last_sample_items:
                        tid = int(it["track_id"])
                        trail_lookup.setdefault(tid, []).append(
                            (int(round(it["ground_u"])), int(round(it["ground_v"])))
                        )
                        if len(trail_lookup[tid]) > 18:
                            trail_lookup[tid] = trail_lookup[tid][-18:]
                elif sampled_keys and latest_sample_idx < 0:
                    last_sample_items = []

                active_evs = [
                    ev
                    for ev in safety_out.events
                    if ev.start_timestamp_sec - 0.5 <= t2 <= ev.end_timestamp_sec + 0.5
                ]
                annot_frame = _draw_annotations_on_frame(
                    frame2,
                    f_idx2,
                    t2,
                    last_sample_items,
                    trail_lookup,
                    active_evs,
                    conflict_zones_px,
                    is_calibrated,
                )
                writer.write(annot_frame)

                # Export privacy-masked evidence frames & clips
                privacy_boxes = [(it["bbox"], it["semantic_class"]) for it in last_sample_items]
                for ev_id, ev in zip(event_ids, safety_out.events):
                    if ev_id not in saved_event_images and abs(f_idx2 - ev.peak_frame_idx) <= max(0, step // 2):
                        ev_img_path = job_out_dir / f"{ev_id}.jpg"
                        masked_frame = _apply_privacy_mask(annot_frame, privacy_boxes)
                        cv2.imwrite(str(ev_img_path), masked_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        saved_event_images[ev_id] = str(ev_img_path)

                    if ev_id in clip_writers:
                        cw, _cr, _cf, w_start, w_end = clip_writers[ev_id]
                        if w_start <= t2 <= w_end:
                            cw.write(_apply_privacy_mask(annot_frame, privacy_boxes))

                f_idx2 += 1
                peak_mem_mb = max(peak_mem_mb, proc.memory_info().rss / (1024 * 1024))
        finally:
            cap2.release()
            writer.release()
            for cw, _cr, _cf, _, _ in clip_writers.values():
                cw.release()

        with session_scope() as db:
            j = db.get(AnalysisJob, job_id)
            if j:
                j.progress_pct = 86.0

        if transcode_to_browser_mp4(raw_annot_path, final_annot_path):
            raw_annot_path.unlink(missing_ok=True)
        else:
            raw_annot_path.replace(final_annot_path)

        saved_event_clips: Dict[str, str] = {}
        for ev_id, (_cw, c_raw, c_fin, _, _) in clip_writers.items():
            if c_raw.exists() and c_raw.stat().st_size > 1000:
                if transcode_to_browser_mp4(c_raw, c_fin):
                    c_raw.unlink(missing_ok=True)
                    saved_event_clips[ev_id] = str(c_fin)
                else:
                    c_raw.replace(c_fin)
                    saved_event_clips[ev_id] = str(c_fin)
            else:
                c_raw.unlink(missing_ok=True)

        # Render spatial heatmap image
        heatmap_path = job_out_dir / "heatmap.png"
        if first_frame_bgr is not None:
            ev_dicts = [
                {"image_u": e.image_u, "image_v": e.image_v, "risk_level": e.risk_level}
                for e in safety_out.events
            ]
            render_heatmap_overlay(first_frame_bgr, ev_dicts, heatmap_path, conflict_zones=conflict_zones_px)

        elapsed_sec = max(1e-3, time.perf_counter() - t_start)
        eff_fps = round(sampled_count / elapsed_sec, 2)

        # Persist tracks, trajectories, events, and job summary atomically
        with session_scope() as db:
            j = db.get(AnalysisJob, job_id)
            if not j:
                return

            for et in safety_out.tracks:
                tobj = TrackedObject(
                    job_id=job_id,
                    track_id=et.track_id,
                    object_class=et.semantic_class,
                    raw_class=et.raw_class,
                    mean_confidence=et.mean_confidence,
                    rider_association_score=et.rider_association_score,
                    uncertainty_flag=et.uncertainty_flag,
                    associated_vehicle_track_id=et.associated_vehicle_track_id,
                    first_timestamp=et.first_timestamp,
                    last_timestamp=et.last_timestamp,
                    observation_count=et.observation_count,
                    predicted_point_count=et.predicted_count,
                    mean_speed_mps=et.mean_speed_mps,
                    max_speed_mps=et.max_speed_mps,
                )
                db.add(tobj)
                db.flush()

                traj_objs = [
                    TrajectoryPoint(
                        job_id=job_id,
                        tracked_object_id=tobj.id,
                        track_id=et.track_id,
                        frame_idx=pt.frame_idx,
                        timestamp_sec=pt.timestamp_sec,
                        bbox_x1=pt.bbox[0],
                        bbox_y1=pt.bbox[1],
                        bbox_x2=pt.bbox[2],
                        bbox_y2=pt.bbox[3],
                        ground_u=pt.ground_u,
                        ground_v=pt.ground_v,
                        world_x=pt.world_x,
                        world_y=pt.world_y,
                        vx_mps=pt.vx_mps,
                        vy_mps=pt.vy_mps,
                        speed_mps=pt.speed_mps,
                        speed_px_per_sec=pt.speed_px_per_sec,
                        heading_deg=pt.heading_deg,
                        confidence=pt.confidence,
                        is_predicted=pt.is_predicted,
                    )
                    for pt in et.points
                ]
                db.add_all(traj_objs)

            for ev_id, ev in zip(event_ids, safety_out.events):
                db.add(
                    NearMissEvent(
                        id=ev_id,
                        job_id=job_id,
                        video_id=j.video_id,
                        source_type=j.source_type,
                        start_timestamp_sec=ev.start_timestamp_sec,
                        peak_timestamp_sec=ev.peak_timestamp_sec,
                        end_timestamp_sec=ev.end_timestamp_sec,
                        track_id_a=ev.track_id_a,
                        track_id_b=ev.track_id_b,
                        role_a=ev.role_a,
                        role_b=ev.role_b,
                        conflict_zone_id=ev.conflict_zone_id,
                        conflict_zone_name=ev.conflict_zone_name,
                        min_ttc_sec=ev.min_ttc_sec,
                        t_cpa_sec=ev.t_cpa_sec,
                        pet_sec=ev.pet_sec,
                        simultaneous_occupancy=ev.simultaneous_occupancy,
                        min_predicted_separation_m=ev.min_predicted_separation_m,
                        min_observed_distance_m=ev.min_observed_distance_m,
                        min_pixel_distance=ev.min_pixel_distance,
                        world_x=ev.world_x,
                        world_y=ev.world_y,
                        image_u=ev.image_u,
                        image_v=ev.image_v,
                        risk_level=ev.risk_level,
                        confidence_score=ev.confidence_score,
                        limitations_text=ev.limitations_text,
                        explanation_text=ev.explanation_text,
                        evidence_image_path=saved_event_images.get(ev_id),
                        evidence_clip_path=saved_event_clips.get(ev_id),
                        review_status="unreviewed",
                    )
                )

            j.status = "completed"
            j.progress_pct = 100.0
            j.processed_frames = sampled_count
            j.total_sampled_frames = sampled_count
            j.annotated_video_path = str(final_annot_path)
            j.heatmap_image_path = str(heatmap_path) if heatmap_path.exists() else None
            j.total_tracks = len(safety_out.tracks)
            j.pedestrian_count = safety_out.pedestrian_count
            j.two_wheeler_count = safety_out.two_wheeler_count
            j.ambiguous_rider_count = safety_out.ambiguous_rider_count
            j.eligible_interactions = safety_out.eligible_interactions
            j.near_miss_count = safety_out.near_miss_count
            j.critical_count = safety_out.critical_count
            j.processing_time_sec = round(elapsed_sec, 3)
            j.effective_fps = eff_fps
            j.peak_memory_mb = round(peak_mem_mb, 2)
            j.data_quality_json = json.dumps(safety_out.data_quality)
            j.completed_at = datetime.now(timezone.utc)

    except Exception as exc:
        with session_scope() as db:
            j = db.get(AnalysisJob, job_id)
            if j:
                j.status = "failed"
                j.error_message = str(exc)
                j.completed_at = datetime.now(timezone.utc)
