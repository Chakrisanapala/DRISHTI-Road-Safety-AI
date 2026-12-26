from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from app.calibration.homography import transform_polygon_to_world, validate_and_compute_homography
from app.core.config import get_settings
from app.detection.detector import validate_and_inspect_video
from app.models.entities import CalibrationProfile, ConflictZone, Video
from app.services.pipeline import run_analysis_job
from app.services.synthetic_generator import (
    CANONICAL_CROSSWALK_WORLD,
    CANONICAL_IMAGE_POINTS,
    CANONICAL_ROAD_WORLD,
    CANONICAL_WORLD_POINTS,
    generate_synthetic_scenario_suite,
)
from app.models.entities import AnalysisJob


def ensure_synthetic_suite_seeded(
    db: Session,
    auto_analyze_demo: bool = False,
) -> Dict[str, Any]:
    """
    Generate the 10 reproducible synthetic scenarios on disk and register them in SQLite
    strictly marked with source_type='synthetic_demo'.
    """
    settings = get_settings()
    manifests = generate_synthetic_scenario_suite(settings.synthetic_dir, fps=10.0)

    # Create or reuse canonical synthetic calibration profile
    cal_id = "cal_synthetic_canonical"
    cal_profile = db.get(CalibrationProfile, cal_id)
    cal_res = validate_and_compute_homography(CANONICAL_IMAGE_POINTS, CANONICAL_WORLD_POINTS)

    if cal_profile is None and cal_res.is_valid and cal_res.homography_matrix is not None:
        import cv2
        import numpy as np

        H_inv = np.linalg.inv(np.asarray(cal_res.homography_matrix, dtype=np.float64))

        def _w2px(pts: List[List[float]]) -> List[List[float]]:
            arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
            out = cv2.perspectiveTransform(arr, H_inv).reshape(-1, 2)
            return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in out]

        crosswalk_px = _w2px(CANONICAL_CROSSWALK_WORLD)
        road_px = _w2px(CANONICAL_ROAD_WORLD)

        cal_profile = CalibrationProfile(
            id=cal_id,
            name="Synthetic Intersection Canonical Calibration (24m x 14m)",
            description="Ground-plane homography for the deterministic DRISHTI 1280x720 synthetic crosswalk suite.",
            image_points_json=json.dumps(CANONICAL_IMAGE_POINTS),
            world_points_json=json.dumps(CANONICAL_WORLD_POINTS),
            homography_matrix_json=json.dumps(cal_res.homography_matrix),
            reprojection_error_m=cal_res.reprojection_error_m,
            reprojection_error_px=cal_res.reprojection_error_px,
            condition_number=cal_res.condition_number,
            is_valid=True,
            validation_message=cal_res.validation_message,
            road_regions_json=json.dumps(
                [
                    {
                        "name": "Main Two-Way Carriageway",
                        "polygon_px": road_px,
                        "polygon_world": CANONICAL_ROAD_WORLD,
                    }
                ]
            ),
        )
        db.add(cal_profile)
        db.flush()

        db.add(
            ConflictZone(
                id="cz_synthetic_crosswalk",
                calibration_profile_id=cal_id,
                name="Primary Zebra Crosswalk",
                zone_type="pedestrian_crossing",
                polygon_px_json=json.dumps(crosswalk_px),
                polygon_world_json=json.dumps(CANONICAL_CROSSWALK_WORLD),
            )
        )
        db.commit()

        # Also save standalone example calibration JSON under data/calibration/
        cal_json_path = settings.calibration_dir / "synthetic_canonical_calibration.json"
        cal_json_path.write_text(
            json.dumps(
                {
                    "name": cal_profile.name,
                    "image_points": CANONICAL_IMAGE_POINTS,
                    "world_points": CANONICAL_WORLD_POINTS,
                    "homography_matrix": cal_res.homography_matrix,
                    "conflict_zone_world": CANONICAL_CROSSWALK_WORLD,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    registered_videos: List[str] = []
    analyzed_jobs: List[str] = []

    for item in manifests:
        sc_name = item["scenario_name"]
        vid_id = f"vid_syn_{sc_name[:44]}"
        existing = db.get(Video, vid_id)
        v_path = Path(item["video_path"])
        t_path = Path(item["thumbnail_path"])
        meta = validate_and_inspect_video(v_path)

        cal_ref = None if item.get("invalid_calibration") else cal_id

        if existing is None:
            existing = Video(
                id=vid_id,
                filename=v_path.name,
                original_name=item["title"],
                file_path=str(v_path),
                thumbnail_path=str(t_path) if t_path.exists() else None,
                source_type="synthetic_demo",
                scenario_name=sc_name,
                ground_truth_path=item["truth_path"],
                duration_sec=meta.duration_sec,
                fps=meta.fps,
                width=meta.width,
                height=meta.height,
                frame_count=meta.frame_count,
                file_size_bytes=meta.file_size_bytes,
                calibration_profile_id=cal_ref,
                notes=item["notes"],
            )
            db.add(existing)
            db.commit()
        registered_videos.append(vid_id)

        if auto_analyze_demo:
            has_done = (
                db.query(AnalysisJob)
                .filter(AnalysisJob.video_id == vid_id, AnalysisJob.status == "completed")
                .first()
            )
            if has_done is None:
                job_id = f"job_{uuid.uuid4().hex[:10]}"
                job = AnalysisJob(
                    id=job_id,
                    video_id=vid_id,
                    calibration_profile_id=cal_ref,
                    source_type="synthetic_demo",
                    status="queued",
                    confidence_threshold=0.35,
                    sample_fps=10.0,
                    inference_width=640,
                    use_onnx=False,
                    detection_mode="synthetic_truth",
                )
                db.add(job)
                db.commit()
                run_analysis_job(job_id)
                analyzed_jobs.append(job_id)

    return {
        "scenarios_generated": len(manifests),
        "video_ids": registered_videos,
        "analyzed_job_ids": analyzed_jobs,
    }
