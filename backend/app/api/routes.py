from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import psutil
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.analytics.heatmap import compute_spatial_heatmap_data
from app.analytics.simulator import run_intervention_simulation
from app.calibration.homography import (
    render_calibration_preview,
    transform_polygon_to_world,
    validate_and_compute_homography,
)
from app.core.config import get_settings
from app.core.database import get_db
from app.detection.detector import ALLOWED_VIDEO_EXTENSIONS, transcode_to_browser_mp4, validate_and_inspect_video
from app.models.entities import (
    AnalysisJob,
    CalibrationProfile,
    ConflictZone,
    EventReview,
    NearMissEvent,
    SafetyReport,
    SimulationScenario,
    TrackedObject,
    TrajectoryPoint,
    Video,
)
from app.reports.report_builder import build_safety_pdf_report, export_events_csv
from app.safety.engine import EnrichedPoint, EnrichedTrack
from app.schemas.api_schemas import (
    AnalysisStartRequest,
    CalibrationCreateRequest,
    CalibrationResponse,
    CalibrationValidateRequest,
    EventResponse,
    EventReviewRequest,
    JobResponse,
    ReportGenerateRequest,
    SettingsUpdateRequest,
    SimulationRequest,
    VideoResponse,
)
from app.services.pipeline import submit_analysis_job
from app.services.seed_service import ensure_synthetic_suite_seeded
from app.services.settings_service import get_risk_thresholds, get_runtime_settings, update_runtime_settings


router = APIRouter(prefix="/api", tags=["DRISHTI API"])


def _to_media_url(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    settings = get_settings()
    try:
        rel = Path(path_str).resolve().relative_to(settings.data_dir.resolve())
        return f"/api/media/{rel.as_posix()}"
    except Exception:
        return None


def _video_to_schema(v: Video) -> VideoResponse:
    return VideoResponse(
        id=v.id,
        filename=v.filename,
        original_name=v.original_name,
        source_type=v.source_type,
        scenario_name=v.scenario_name,
        duration_sec=v.duration_sec,
        fps=v.fps,
        width=v.width,
        height=v.height,
        frame_count=v.frame_count,
        file_size_bytes=v.file_size_bytes,
        calibration_profile_id=v.calibration_profile_id,
        video_url=_to_media_url(v.file_path) or "",
        thumbnail_url=_to_media_url(v.thumbnail_path),
        notes=v.notes,
        created_at=v.created_at,
    )


def _cal_to_schema(c: CalibrationProfile) -> CalibrationResponse:
    return CalibrationResponse(
        id=c.id,
        name=c.name,
        description=c.description,
        video_id=c.video_id,
        image_points=json.loads(c.image_points_json),
        world_points=json.loads(c.world_points_json),
        homography_matrix=json.loads(c.homography_matrix_json) if c.homography_matrix_json else None,
        reprojection_error_m=c.reprojection_error_m,
        reprojection_error_px=c.reprojection_error_px,
        condition_number=c.condition_number,
        is_valid=c.is_valid,
        validation_message=c.validation_message,
        road_regions=json.loads(c.road_regions_json or "[]"),
        conflict_zones=[
            {
                "id": cz.id,
                "name": cz.name,
                "zone_type": cz.zone_type,
                "polygon_px": json.loads(cz.polygon_px_json),
                "polygon_world": json.loads(cz.polygon_world_json) if cz.polygon_world_json else None,
            }
            for cz in c.conflict_zones
        ],
        preview_url=_to_media_url(c.preview_image_path),
        created_at=c.created_at,
    )


def _job_to_schema(j: AnalysisJob, video_name: Optional[str] = None) -> JobResponse:
    return JobResponse(
        id=j.id,
        video_id=j.video_id,
        video_name=video_name or (j.video.original_name if j.video else None),
        calibration_profile_id=j.calibration_profile_id,
        source_type=j.source_type,
        status=j.status,
        progress_pct=j.progress_pct,
        processed_frames=j.processed_frames,
        total_sampled_frames=j.total_sampled_frames,
        confidence_threshold=j.confidence_threshold,
        sample_fps=j.sample_fps,
        inference_width=j.inference_width,
        use_onnx=j.use_onnx,
        is_calibrated_run=j.is_calibrated_run,
        detection_mode=j.detection_mode,
        annotated_video_url=_to_media_url(j.annotated_video_path),
        heatmap_image_url=_to_media_url(j.heatmap_image_path),
        total_tracks=j.total_tracks,
        pedestrian_count=j.pedestrian_count,
        two_wheeler_count=j.two_wheeler_count,
        ambiguous_rider_count=j.ambiguous_rider_count,
        eligible_interactions=j.eligible_interactions,
        near_miss_count=j.near_miss_count,
        critical_count=j.critical_count,
        processing_time_sec=j.processing_time_sec,
        effective_fps=j.effective_fps,
        peak_memory_mb=j.peak_memory_mb,
        data_quality=json.loads(j.data_quality_json or "{}"),
        error_message=j.error_message,
        created_at=j.created_at,
        started_at=j.started_at,
        completed_at=j.completed_at,
    )


def _event_to_schema(e: NearMissEvent, video_name: Optional[str] = None) -> EventResponse:
    return EventResponse(
        id=e.id,
        job_id=e.job_id,
        video_id=e.video_id,
        video_name=video_name,
        source_type=e.source_type,
        start_timestamp_sec=e.start_timestamp_sec,
        peak_timestamp_sec=e.peak_timestamp_sec,
        end_timestamp_sec=e.end_timestamp_sec,
        track_id_a=e.track_id_a,
        track_id_b=e.track_id_b,
        role_a=e.role_a,
        role_b=e.role_b,
        conflict_zone_id=e.conflict_zone_id,
        conflict_zone_name=e.conflict_zone_name,
        min_ttc_sec=e.min_ttc_sec,
        t_cpa_sec=e.t_cpa_sec,
        pet_sec=e.pet_sec,
        simultaneous_occupancy=e.simultaneous_occupancy,
        min_predicted_separation_m=e.min_predicted_separation_m,
        min_observed_distance_m=e.min_observed_distance_m,
        min_pixel_distance=e.min_pixel_distance,
        world_x=e.world_x,
        world_y=e.world_y,
        image_u=e.image_u,
        image_v=e.image_v,
        risk_level=e.risk_level,
        confidence_score=e.confidence_score,
        limitations_text=e.limitations_text,
        explanation_text=e.explanation_text,
        evidence_image_url=_to_media_url(e.evidence_image_path),
        evidence_clip_url=_to_media_url(e.evidence_clip_path),
        review_status=e.review_status,
        created_at=e.created_at,
    )


def _apply_source_filter(query, col, source_filter: str):
    if source_filter == "real":
        return query.filter(col.in_(["real_upload", "real_sample"]))
    if source_filter == "synthetic_demo":
        return query.filter(col == "synthetic_demo")
    return query


@router.get("/health")
def health_check() -> Dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/media/{rel_path:path}")
def serve_media(rel_path: str, request: Request):
    settings = get_settings()
    base = settings.data_dir.resolve()
    target = (base / rel_path).resolve()
    if not str(target).startswith(str(base)) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")

    suffix = target.suffix.lower()
    media_map = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".ogv": "video/ogg",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".svg": "image/svg+xml",
    }
    mime = media_map.get(suffix, "application/octet-stream")
    file_size = target.stat().st_size
    range_header = request.headers.get("range")

    if range_header and suffix in {".mp4", ".webm", ".ogv", ".mov"}:
        bytes_unit, _, byte_range = range_header.partition("=")
        if bytes_unit.strip().lower() == "bytes":
            start_s, _, end_s = byte_range.partition("-")
            start = int(start_s) if start_s.strip() else 0
            end = int(end_s) if end_s.strip() else file_size - 1
            start = max(0, min(start, file_size - 1))
            end = max(start, min(end, file_size - 1))
            chunk_len = end - start + 1

            def _iter_file():
                with target.open("rb") as fh:
                    fh.seek(start)
                    rem = chunk_len
                    while rem > 0:
                        buf = fh.read(min(65536, rem))
                        if not buf:
                            break
                        rem -= len(buf)
                        yield buf

            return StreamingResponse(
                _iter_file(),
                status_code=206,
                media_type=mime,
                headers={
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(chunk_len),
                },
            )

    return FileResponse(str(target), media_type=mime, headers={"Accept-Ranges": "bytes"})


@router.get("/system/diagnostics")
def system_diagnostics(db: Session = Depends(get_db)) -> Dict[str, Any]:
    settings = get_settings()
    proc = psutil.Process()
    vm = psutil.virtual_memory()
    pt_exists = Path(settings.model_path).exists()
    onnx_exists = Path(settings.onnx_model_path).exists()
    db_file = settings.data_dir / "drishti.db"

    import torch
    import ultralytics

    return {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "ram_available_gb": round(vm.available / (1024 ** 3), 2),
        "process_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
        "opencv_version": cv2.__version__,
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "yolo11n_pt_available": pt_exists,
        "yolo11n_onnx_available": onnx_exists,
        "database_size_kb": round(db_file.stat().st_size / 1024, 1) if db_file.exists() else 0.0,
        "video_count": db.query(Video).count(),
        "job_count": db.query(AnalysisJob).count(),
        "event_count": db.query(NearMissEvent).count(),
        "privacy_guarantees": [
            "100% local CPU video processing (no cloud upload)",
            "No facial recognition or individual identity tracking",
            "No automatic number plate recognition (ANPR)",
            "Privacy masking applied to exported evidence frames and clips",
        ],
    }


@router.get("/settings")
def get_settings_endpoint(db: Session = Depends(get_db)) -> Dict[str, Any]:
    return get_runtime_settings(db)


@router.put("/settings")
def update_settings_endpoint(payload: SettingsUpdateRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return update_runtime_settings(db, payload.model_dump(exclude_none=True))


@router.post("/settings/cleanup-retention")
def cleanup_old_records(db: Session = Depends(get_db)) -> Dict[str, Any]:
    cfg = get_runtime_settings(db)
    days = int(cfg.get("data_retention_days", 30))
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    old_jobs = db.query(AnalysisJob).filter(AnalysisJob.created_at < cutoff).all()
    removed = 0
    settings = get_settings()
    for j in old_jobs:
        out_dir = settings.outputs_dir / j.id
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        db.delete(j)
        removed += 1
    db.commit()
    return {"removed_jobs": removed, "retention_days": days}


@router.get("/videos", response_model=List[VideoResponse])
def list_videos(
    source_filter: str = Query("all", pattern="^(all|real|synthetic_demo)$"),
    db: Session = Depends(get_db),
) -> List[VideoResponse]:
    q = _apply_source_filter(db.query(Video), Video.source_type, source_filter)
    videos = q.order_by(Video.created_at.desc()).all()
    return [_video_to_schema(v) for v in videos]


@router.post("/videos/upload", response_model=VideoResponse)
async def upload_video(
    file: UploadFile = File(...),
    source_type: str = Form("real_upload"),
    calibration_profile_id: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
    db: Session = Depends(get_db),
) -> VideoResponse:
    settings = get_settings()
    orig_name = Path(file.filename or "upload.mp4").name
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported: MP4, AVI, MOV, WEBM.",
        )

    if source_type not in {"real_upload", "real_sample", "synthetic_demo"}:
        source_type = "real_upload"

    vid_id = f"vid_{uuid.uuid4().hex[:10]}"
    raw_dest = settings.uploads_dir / f"{vid_id}_orig{ext}"
    max_bytes = settings.max_upload_mb * 1024 * 1024

    written = 0
    try:
        with raw_dest.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {settings.max_upload_mb} MB upload limit.",
                    )
                out_fh.write(chunk)

        thumb_path = settings.uploads_dir / f"{vid_id}_thumb.jpg"
        meta = validate_and_inspect_video(raw_dest, thumbnail_path=thumb_path)

        final_dest = settings.uploads_dir / f"{vid_id}.mp4"
        if ext in {".avi", ".mov", ".ogv", ".mkv"}:
            if transcode_to_browser_mp4(raw_dest, final_dest):
                raw_dest.unlink(missing_ok=True)
            else:
                final_dest = raw_dest
        else:
            raw_dest.replace(final_dest)

        video = Video(
            id=vid_id,
            filename=final_dest.name,
            original_name=orig_name,
            file_path=str(final_dest),
            thumbnail_path=str(thumb_path) if thumb_path.exists() else None,
            source_type=source_type,
            duration_sec=meta.duration_sec,
            fps=meta.fps,
            width=meta.width,
            height=meta.height,
            frame_count=meta.frame_count,
            file_size_bytes=final_dest.stat().st_size,
            calibration_profile_id=calibration_profile_id or None,
            notes=notes,
        )
        db.add(video)
        db.commit()
        db.refresh(video)
        return _video_to_schema(video)
    except HTTPException:
        raw_dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        raw_dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video upload: {exc}")


@router.post("/videos/generate-synthetic-suite")
def generate_synthetic_suite_endpoint(
    auto_analyze: bool = Query(True),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return ensure_synthetic_suite_seeded(db, auto_analyze_demo=auto_analyze)


@router.delete("/videos/{video_id}")
def delete_video(video_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    video = db.get(Video, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found.")
    settings = get_settings()
    for job in video.jobs:
        shutil.rmtree(settings.outputs_dir / job.id, ignore_errors=True)
    # Only delete uploaded file if inside uploads_dir (keep reusable sample/synthetic assets unless deleted)
    vpath = Path(video.file_path)
    if vpath.exists() and str(settings.uploads_dir.resolve()) in str(vpath.resolve()):
        vpath.unlink(missing_ok=True)
    if video.thumbnail_path:
        tpath = Path(video.thumbnail_path)
        if tpath.exists() and str(settings.uploads_dir.resolve()) in str(tpath.resolve()):
            tpath.unlink(missing_ok=True)
    db.delete(video)
    db.commit()
    return {"deleted": video_id}


@router.get("/calibrations", response_model=List[CalibrationResponse])
def list_calibrations(db: Session = Depends(get_db)) -> List[CalibrationResponse]:
    cals = db.query(CalibrationProfile).order_by(CalibrationProfile.created_at.desc()).all()
    return [_cal_to_schema(c) for c in cals]


@router.post("/calibrations/validate")
def validate_calibration_endpoint(payload: CalibrationValidateRequest) -> Dict[str, Any]:
    res = validate_and_compute_homography(payload.image_points, payload.world_points)
    return {
        "is_valid": res.is_valid,
        "homography_matrix": res.homography_matrix,
        "reprojection_error_m": res.reprojection_error_m,
        "reprojection_error_px": res.reprojection_error_px,
        "condition_number": res.condition_number,
        "validation_message": res.validation_message,
    }


@router.post("/calibrations", response_model=CalibrationResponse)
def create_calibration(payload: CalibrationCreateRequest, db: Session = Depends(get_db)) -> CalibrationResponse:
    res = validate_and_compute_homography(payload.image_points, payload.world_points)
    if not res.is_valid or res.homography_matrix is None:
        raise HTTPException(status_code=400, detail=res.validation_message)

    cal_id = f"cal_{uuid.uuid4().hex[:10]}"
    H = res.homography_matrix

    regions = []
    for reg in payload.road_regions:
        poly_px = reg.get("polygon_px") or []
        regions.append(
            {
                "name": reg.get("name", "Road Region"),
                "polygon_px": poly_px,
                "polygon_world": transform_polygon_to_world(H, poly_px),
            }
        )

    cal = CalibrationProfile(
        id=cal_id,
        name=payload.name,
        description=payload.description,
        video_id=payload.video_id,
        image_points_json=json.dumps(payload.image_points),
        world_points_json=json.dumps(payload.world_points),
        homography_matrix_json=json.dumps(H),
        reprojection_error_m=res.reprojection_error_m,
        reprojection_error_px=res.reprojection_error_px,
        condition_number=res.condition_number,
        is_valid=True,
        validation_message=res.validation_message,
        road_regions_json=json.dumps(regions),
    )
    db.add(cal)
    db.flush()

    zones_payload = []
    for cz in payload.conflict_zones:
        poly_px = cz.get("polygon_px") or []
        poly_w = transform_polygon_to_world(H, poly_px)
        zone_obj = ConflictZone(
            id=f"cz_{uuid.uuid4().hex[:8]}",
            calibration_profile_id=cal_id,
            video_id=payload.video_id,
            name=cz.get("name", "Pedestrian Crossing"),
            zone_type=cz.get("zone_type", "pedestrian_crossing"),
            polygon_px_json=json.dumps(poly_px),
            polygon_world_json=json.dumps(poly_w),
        )
        db.add(zone_obj)
        zones_payload.append({"id": zone_obj.id, "name": zone_obj.name, "polygon_px": poly_px, "polygon_world": poly_w})

    # Render preview if associated video exists
    if payload.video_id:
        vid = db.get(Video, payload.video_id)
        if vid:
            vid.calibration_profile_id = cal_id
            frame = None
            if vid.thumbnail_path and Path(vid.thumbnail_path).exists():
                frame = cv2.imread(vid.thumbnail_path)
            if frame is None and Path(vid.file_path).exists():
                cap = cv2.VideoCapture(vid.file_path)
                ok, f = cap.read()
                cap.release()
                if ok:
                    frame = f
            if frame is not None:
                settings = get_settings()
                prev_path = settings.calibration_dir / f"{cal_id}_preview.png"
                prev_img = render_calibration_preview(
                    frame, H, payload.image_points, payload.world_points, regions, zones_payload
                )
                cv2.imwrite(str(prev_path), prev_img)
                cal.preview_image_path = str(prev_path)

    db.commit()
    db.refresh(cal)
    return _cal_to_schema(cal)


@router.post("/calibrations/{cal_id}/preview")
def generate_calibration_preview(
    cal_id: str,
    video_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    cal = db.get(CalibrationProfile, cal_id)
    if not cal or not cal.is_valid or not cal.homography_matrix_json:
        raise HTTPException(status_code=404, detail="Valid calibration profile not found.")
    vid = db.get(Video, video_id or cal.video_id) if (video_id or cal.video_id) else None
    if not vid:
        raise HTTPException(status_code=400, detail="Video ID required to render calibration preview.")

    frame = None
    if vid.thumbnail_path and Path(vid.thumbnail_path).exists():
        frame = cv2.imread(vid.thumbnail_path)
    if frame is None and Path(vid.file_path).exists():
        cap = cv2.VideoCapture(vid.file_path)
        ok, f = cap.read()
        cap.release()
        if ok:
            frame = f
    if frame is None:
        raise HTTPException(status_code=400, detail="Unable to extract frame from video.")

    H = json.loads(cal.homography_matrix_json)
    img_pts = json.loads(cal.image_points_json)
    wld_pts = json.loads(cal.world_points_json)
    regions = json.loads(cal.road_regions_json or "[]")
    zones = [{"name": cz.name, "polygon_px": json.loads(cz.polygon_px_json), "polygon_world": json.loads(cz.polygon_world_json or "[]")} for cz in cal.conflict_zones]

    settings = get_settings()
    prev_path = settings.calibration_dir / f"{cal.id}_preview.png"
    prev_img = render_calibration_preview(frame, H, img_pts, wld_pts, regions, zones)
    cv2.imwrite(str(prev_path), prev_img)
    cal.preview_image_path = str(prev_path)
    db.commit()
    return {"preview_url": _to_media_url(str(prev_path))}


@router.delete("/calibrations/{cal_id}")
def delete_calibration(cal_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    cal = db.get(CalibrationProfile, cal_id)
    if not cal:
        raise HTTPException(status_code=404, detail="Calibration profile not found.")
    db.delete(cal)
    db.commit()
    return {"deleted": cal_id}


@router.get("/jobs", response_model=List[JobResponse])
def list_jobs(
    source_filter: str = Query("all", pattern="^(all|real|synthetic_demo)$"),
    db: Session = Depends(get_db),
) -> List[JobResponse]:
    q = _apply_source_filter(db.query(AnalysisJob), AnalysisJob.source_type, source_filter)
    jobs = q.order_by(AnalysisJob.created_at.desc()).all()
    return [_job_to_schema(j) for j in jobs]


@router.post("/jobs", response_model=JobResponse)
def start_analysis_job(payload: AnalysisStartRequest, db: Session = Depends(get_db)) -> JobResponse:
    video = db.get(Video, payload.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found.")

    cal_id = payload.calibration_profile_id if payload.calibration_profile_id is not None else video.calibration_profile_id
    if cal_id == "":
        cal_id = None

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job = AnalysisJob(
        id=job_id,
        video_id=video.id,
        calibration_profile_id=cal_id,
        source_type=video.source_type,
        status="queued",
        confidence_threshold=payload.confidence_threshold,
        sample_fps=payload.sample_fps,
        inference_width=payload.inference_width,
        use_onnx=payload.use_onnx,
        detection_mode=payload.detection_mode,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    submit_analysis_job(job_id)
    return _job_to_schema(job, video.original_name)


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: str, db: Session = Depends(get_db)) -> JobResponse:
    job = db.get(AnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    return _job_to_schema(job)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.get(AnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    if job.status in {"completed", "failed", "cancelled"}:
        return {"id": job.id, "status": job.status}
    job.cancel_requested = True
    if job.status == "queued":
        job.status = "cancelled"
        job.completed_at = datetime.now(timezone.utc)
    db.commit()
    return {"id": job.id, "status": job.status, "cancel_requested": True}


@router.get("/jobs/{job_id}/tracks")
def get_job_tracks(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.get(AnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    objs = db.query(TrackedObject).filter(TrackedObject.job_id == job_id).order_by(TrackedObject.track_id.asc()).all()
    pts = (
        db.query(TrajectoryPoint)
        .filter(TrajectoryPoint.job_id == job_id)
        .order_by(TrajectoryPoint.timestamp_sec.asc(), TrajectoryPoint.track_id.asc())
        .all()
    )
    by_track: Dict[int, List[Dict[str, Any]]] = {}
    for p in pts:
        by_track.setdefault(p.track_id, []).append(
            {
                "frame_idx": p.frame_idx,
                "timestamp_sec": p.timestamp_sec,
                "bbox": [p.bbox_x1, p.bbox_y1, p.bbox_x2, p.bbox_y2],
                "ground_u": p.ground_u,
                "ground_v": p.ground_v,
                "world_x": p.world_x,
                "world_y": p.world_y,
                "speed_mps": p.speed_mps,
                "speed_px_per_sec": p.speed_px_per_sec,
                "heading_deg": p.heading_deg,
                "confidence": p.confidence,
                "is_predicted": p.is_predicted,
            }
        )
    return {
        "job_id": job_id,
        "is_calibrated": job.is_calibrated_run,
        "tracks": [
            {
                "track_id": o.track_id,
                "object_class": o.object_class,
                "raw_class": o.raw_class,
                "mean_confidence": o.mean_confidence,
                "rider_association_score": o.rider_association_score,
                "uncertainty_flag": o.uncertainty_flag,
                "associated_vehicle_track_id": o.associated_vehicle_track_id,
                "mean_speed_mps": o.mean_speed_mps,
                "max_speed_mps": o.max_speed_mps,
                "observation_count": o.observation_count,
                "predicted_point_count": o.predicted_point_count,
                "points": by_track.get(o.track_id, []),
            }
            for o in objs
        ],
    }


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.get(AnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    settings = get_settings()
    shutil.rmtree(settings.outputs_dir / job_id, ignore_errors=True)
    db.delete(job)
    db.commit()
    return {"deleted": job_id}


@router.get("/dashboard/overview")
def dashboard_overview(
    source_filter: str = Query("all", pattern="^(all|real|synthetic_demo)$"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    v_q = _apply_source_filter(db.query(Video), Video.source_type, source_filter)
    j_q = _apply_source_filter(
        db.query(AnalysisJob).filter(AnalysisJob.status == "completed"),
        AnalysisJob.source_type,
        source_filter,
    )
    e_q = _apply_source_filter(db.query(NearMissEvent), NearMissEvent.source_type, source_filter)

    videos = v_q.all()
    jobs = j_q.order_by(AnalysisJob.created_at.desc()).all()
    events = e_q.order_by(NearMissEvent.created_at.desc()).all()

    total_tracks = sum(j.total_tracks for j in jobs)
    pedestrians = sum(j.pedestrian_count for j in jobs)
    two_wheelers = sum(j.two_wheeler_count for j in jobs)
    eligible = sum(j.eligible_interactions for j in jobs)
    near_misses = sum(j.near_miss_count for j in jobs)
    critical = sum(j.critical_count for j in jobs)

    rate_per_100 = round((near_misses / eligible) * 100.0, 2) if eligible > 0 else 0.0

    risk_dist: Dict[str, int] = {"Critical": 0, "High": 0, "Moderate": 0, "Low": 0, "Insufficient evidence": 0}
    for ev in events:
        risk_dist[ev.risk_level] = risk_dist.get(ev.risk_level, 0) + 1

    # Event timeline binned by 2-second intervals across analyzed footage
    timeline_bins: Dict[str, Dict[str, Any]] = {}
    for ev in events:
        b = int(ev.peak_timestamp_sec // 2) * 2
        key = f"{b}-{b + 2}s"
        if key not in timeline_bins:
            timeline_bins[key] = {"bucket": key, "sort_key": b, "total": 0, "critical": 0, "high": 0}
        timeline_bins[key]["total"] += 1
        if ev.risk_level == "Critical":
            timeline_bins[key]["critical"] += 1
        elif ev.risk_level == "High":
            timeline_bins[key]["high"] += 1
    timeline = sorted(timeline_bins.values(), key=lambda x: x["sort_key"])

    cal_jobs = sum(1 for j in jobs if j.is_calibrated_run)
    confs = []
    occ_ratios = []
    for j in jobs:
        try:
            dq = json.loads(j.data_quality_json or "{}")
            if dq.get("mean_detection_confidence"):
                confs.append(float(dq["mean_detection_confidence"]))
            if dq.get("occluded_prediction_ratio") is not None:
                occ_ratios.append(float(dq["occluded_prediction_ratio"]))
        except Exception:
            pass

    real_jobs_n = db.query(AnalysisJob).filter(AnalysisJob.status == "completed", AnalysisJob.source_type != "synthetic_demo").count()
    syn_jobs_n = db.query(AnalysisJob).filter(AnalysisJob.status == "completed", AnalysisJob.source_type == "synthetic_demo").count()

    return {
        "source_filter": source_filter,
        "kpis": {
            "total_videos_analysed": len({j.video_id for j in jobs}),
            "total_uploaded_videos": len(videos),
            "total_road_users_tracked": total_tracks,
            "pedestrians_identified": pedestrians,
            "two_wheelers_identified": two_wheelers,
            "potential_near_miss_events": near_misses,
            "critical_interactions": critical,
            "eligible_interactions": eligible,
            "near_misses_per_100_eligible": rate_per_100,
        },
        "provenance_counts": {
            "real_completed_jobs": real_jobs_n,
            "synthetic_completed_jobs": syn_jobs_n,
        },
        "risk_distribution": [{"level": k, "count": v} for k, v in risk_dist.items()],
        "event_timeline": timeline,
        "recent_events": [_event_to_schema(e, db.get(Video, e.video_id).original_name if db.get(Video, e.video_id) else None) for e in events[:8]],
        "processing_history": [_job_to_schema(j) for j in jobs[:10]],
        "data_quality": {
            "calibrated_jobs": cal_jobs,
            "uncalibrated_jobs": len(jobs) - cal_jobs,
            "mean_confidence": round(sum(confs) / len(confs), 3) if confs else None,
            "mean_occlusion_prediction_ratio": round(sum(occ_ratios) / len(occ_ratios), 3) if occ_ratios else None,
            "ambiguous_rider_tracks": sum(j.ambiguous_rider_count for j in jobs),
        },
    }


@router.get("/events", response_model=List[EventResponse])
def list_events(
    q: Optional[str] = Query(None),
    risk_level: Optional[str] = Query(None),
    road_user: Optional[str] = Query(None),
    review_status: Optional[str] = Query(None),
    source_filter: str = Query("all", pattern="^(all|real|synthetic_demo)$"),
    video_id: Optional[str] = Query(None),
    job_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
) -> List[EventResponse]:
    query = _apply_source_filter(db.query(NearMissEvent), NearMissEvent.source_type, source_filter)
    if risk_level and risk_level != "all":
        query = query.filter(NearMissEvent.risk_level == risk_level)
    if review_status and review_status != "all":
        query = query.filter(NearMissEvent.review_status == review_status)
    if video_id:
        query = query.filter(NearMissEvent.video_id == video_id)
    if job_id:
        query = query.filter(NearMissEvent.job_id == job_id)

    rows = query.order_by(NearMissEvent.created_at.desc(), NearMissEvent.peak_timestamp_sec.asc()).all()
    video_names = {v.id: v.original_name for v in db.query(Video).all()}
    out: List[EventResponse] = []
    for ev in rows:
        if road_user and road_user != "all":
            if road_user not in ev.role_a and road_user not in ev.role_b:
                continue
        vname = video_names.get(ev.video_id, ev.video_id)
        if q:
            needle = q.lower()
            hay = f"{ev.id} {vname} {ev.role_a} {ev.role_b} {ev.explanation_text} {ev.risk_level}".lower()
            if needle not in hay:
                continue
        out.append(_event_to_schema(ev, vname))
    return out


@router.get("/events/{event_id}")
def get_event_detail(event_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ev = db.get(NearMissEvent, event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    video = db.get(Video, ev.video_id)
    reviews = (
        db.query(EventReview)
        .filter(EventReview.event_id == event_id)
        .order_by(EventReview.created_at.desc())
        .all()
    )

    pts_a = (
        db.query(TrajectoryPoint)
        .filter(TrajectoryPoint.job_id == ev.job_id, TrajectoryPoint.track_id == ev.track_id_a)
        .order_by(TrajectoryPoint.timestamp_sec.asc())
        .all()
    )
    pts_b = (
        db.query(TrajectoryPoint)
        .filter(TrajectoryPoint.job_id == ev.job_id, TrajectoryPoint.track_id == ev.track_id_b)
        .order_by(TrajectoryPoint.timestamp_sec.asc())
        .all()
    )

    return {
        "event": _event_to_schema(ev, video.original_name if video else None),
        "video": _video_to_schema(video) if video else None,
        "reviews": [
            {
                "id": r.id,
                "status": r.status,
                "reviewer_name": r.reviewer_name,
                "notes": r.notes,
                "created_at": r.created_at,
            }
            for r in reviews
        ],
        "trajectories": {
            "track_a": [
                {
                    "t": p.timestamp_sec,
                    "u": p.ground_u,
                    "v": p.ground_v,
                    "x": p.world_x,
                    "y": p.world_y,
                    "speed_mps": p.speed_mps,
                    "bbox": [p.bbox_x1, p.bbox_y1, p.bbox_x2, p.bbox_y2],
                }
                for p in pts_a
            ],
            "track_b": [
                {
                    "t": p.timestamp_sec,
                    "u": p.ground_u,
                    "v": p.ground_v,
                    "x": p.world_x,
                    "y": p.world_y,
                    "speed_mps": p.speed_mps,
                    "bbox": [p.bbox_x1, p.bbox_y1, p.bbox_x2, p.bbox_y2],
                }
                for p in pts_b
            ],
        },
    }


@router.post("/events/{event_id}/review")
def review_event(event_id: str, payload: EventReviewRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ev = db.get(NearMissEvent, event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    ev.review_status = payload.status
    rev = EventReview(
        id=f"rev_{uuid.uuid4().hex[:10]}",
        event_id=event_id,
        status=payload.status,
        reviewer_name=payload.reviewer_name,
        notes=payload.notes,
    )
    db.add(rev)
    db.commit()
    return {"event_id": event_id, "review_status": ev.review_status, "review_id": rev.id}


@router.get("/events/{event_id}/export-evidence")
def export_event_evidence(event_id: str, db: Session = Depends(get_db)):
    ev = db.get(NearMissEvent, event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    if ev.evidence_image_path and Path(ev.evidence_image_path).exists():
        return FileResponse(
            ev.evidence_image_path,
            media_type="image/jpeg",
            filename=f"{event_id}_evidence.jpg",
        )
    raise HTTPException(status_code=404, detail="Evidence image not available for this event.")


@router.get("/heatmap/{job_id}")
def get_job_heatmap(
    job_id: str,
    severity: str = Query("all"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    job = db.get(AnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    video = db.get(Video, job.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found.")

    ev_query = db.query(NearMissEvent).filter(NearMissEvent.job_id == job_id)
    if severity and severity != "all":
        ev_query = ev_query.filter(NearMissEvent.risk_level == severity)
    events = ev_query.all()

    pts = db.query(TrajectoryPoint).filter(TrajectoryPoint.job_id == job_id).all()

    zones: List[Dict[str, Any]] = []
    if job.calibration_profile_id:
        cal = db.get(CalibrationProfile, job.calibration_profile_id)
        if cal:
            for cz in cal.conflict_zones:
                zones.append({"id": cz.id, "name": cz.name, "polygon_px": json.loads(cz.polygon_px_json)})

    ev_dicts = [
        {
            "id": e.id,
            "image_u": e.image_u,
            "image_v": e.image_v,
            "risk_level": e.risk_level,
            "conflict_zone_id": e.conflict_zone_id,
        }
        for e in events
    ]
    pt_dicts = [{"ground_u": p.ground_u, "ground_v": p.ground_v} for p in pts]

    grid_data = compute_spatial_heatmap_data(
        frame_width=video.width,
        frame_height=video.height,
        events=ev_dicts,
        trajectory_points=pt_dicts,
        conflict_zones=zones,
    )
    return {
        "job_id": job_id,
        "video_id": video.id,
        "video_name": video.original_name,
        "source_type": job.source_type,
        "is_calibrated": job.is_calibrated_run,
        "background_url": _to_media_url(video.thumbnail_path),
        "heatmap_overlay_url": _to_media_url(job.heatmap_image_path),
        "conflict_zones": zones,
        "events": ev_dicts,
        **grid_data,
    }


@router.get("/simulations")
def list_simulations(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    sims = db.query(SimulationScenario).order_by(SimulationScenario.created_at.desc()).limit(25).all()
    return [
        {
            "id": s.id,
            "job_id": s.job_id,
            "event_id": s.event_id,
            "name": s.name,
            "speed_scale_factor": s.speed_scale_factor,
            "pedestrian_time_shift_sec": s.pedestrian_time_shift_sec,
            "crossing_shift_m": s.crossing_shift_m,
            "interaction_gap_delta_sec": s.interaction_gap_delta_sec,
            "original": json.loads(s.original_metrics_json),
            "simulated": json.loads(s.simulated_metrics_json),
            "assumptions": json.loads(s.assumptions_json),
            "created_at": s.created_at,
        }
        for s in sims
    ]


@router.post("/simulations/run")
def run_simulation_endpoint(payload: SimulationRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.get(AnalysisJob, payload.job_id)
    if not job or job.status != "completed":
        raise HTTPException(status_code=404, detail="Completed analysis job not found.")
    if not job.is_calibrated_run:
        raise HTTPException(
            status_code=400,
            detail="Intervention simulation requires a calibrated analysis job (valid planar homography).",
        )

    objs = db.query(TrackedObject).filter(TrackedObject.job_id == job.id).all()
    pts = (
        db.query(TrajectoryPoint)
        .filter(TrajectoryPoint.job_id == job.id)
        .order_by(TrajectoryPoint.timestamp_sec.asc())
        .all()
    )
    pts_by_tid: Dict[int, List[EnrichedPoint]] = {}
    for p in pts:
        pts_by_tid.setdefault(p.track_id, []).append(
            EnrichedPoint(
                frame_idx=p.frame_idx,
                timestamp_sec=p.timestamp_sec,
                bbox=[p.bbox_x1, p.bbox_y1, p.bbox_x2, p.bbox_y2],
                ground_u=p.ground_u,
                ground_v=p.ground_v,
                world_x=p.world_x,
                world_y=p.world_y,
                vx_mps=p.vx_mps,
                vy_mps=p.vy_mps,
                speed_mps=p.speed_mps,
                speed_px_per_sec=p.speed_px_per_sec,
                heading_deg=p.heading_deg,
                confidence=p.confidence,
                is_predicted=p.is_predicted,
            )
        )

    enriched = [
        EnrichedTrack(
            track_id=o.track_id,
            semantic_class=o.object_class,
            raw_class=o.raw_class,
            mean_confidence=o.mean_confidence,
            rider_association_score=o.rider_association_score,
            uncertainty_flag=o.uncertainty_flag,
            associated_vehicle_track_id=o.associated_vehicle_track_id,
            points=pts_by_tid.get(o.track_id, []),
        )
        for o in objs
    ]

    zones_world = []
    if job.calibration_profile_id:
        cal = db.get(CalibrationProfile, job.calibration_profile_id)
        if cal:
            for cz in cal.conflict_zones:
                if cz.polygon_world_json:
                    zones_world.append((cz.id, cz.name, json.loads(cz.polygon_world_json)))

    thresholds = get_risk_thresholds(db)
    sim_res = run_intervention_simulation(
        tracks=enriched,
        is_calibrated=True,
        conflict_zones=zones_world,
        speed_scale_factor=payload.speed_scale_factor,
        pedestrian_time_shift_sec=payload.pedestrian_time_shift_sec,
        crossing_shift_m=payload.crossing_shift_m,
        interaction_gap_delta_sec=payload.interaction_gap_delta_sec,
        thresholds=thresholds,
    )

    sim_id = f"sim_{uuid.uuid4().hex[:10]}"
    record = SimulationScenario(
        id=sim_id,
        job_id=job.id,
        event_id=payload.event_id,
        name=payload.name,
        speed_scale_factor=payload.speed_scale_factor,
        pedestrian_time_shift_sec=payload.pedestrian_time_shift_sec,
        crossing_shift_m=payload.crossing_shift_m,
        interaction_gap_delta_sec=payload.interaction_gap_delta_sec,
        original_metrics_json=json.dumps(sim_res["original"]),
        simulated_metrics_json=json.dumps(sim_res["simulated"]),
        assumptions_json=json.dumps(sim_res["assumptions"]),
    )
    db.add(record)
    db.commit()
    return {"id": sim_id, "name": payload.name, **sim_res}


@router.get("/analytics/summary")
def analytics_summary(
    source_filter: str = Query("all", pattern="^(all|real|synthetic_demo)$"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    jobs = _apply_source_filter(
        db.query(AnalysisJob).filter(AnalysisJob.status == "completed"),
        AnalysisJob.source_type,
        source_filter,
    ).all()
    events = _apply_source_filter(db.query(NearMissEvent), NearMissEvent.source_type, source_filter).all()
    tracks = (
        db.query(TrackedObject)
        .filter(TrackedObject.job_id.in_([j.id for j in jobs]))
        .all()
        if jobs
        else []
    )

    user_dist: Dict[str, int] = {}
    for t in tracks:
        user_dist[t.object_class] = user_dist.get(t.object_class, 0) + 1

    sev_dist: Dict[str, int] = {"Critical": 0, "High": 0, "Moderate": 0, "Low": 0, "Insufficient evidence": 0}
    rev_dist: Dict[str, int] = {"unreviewed": 0, "confirmed": 0, "rejected": 0, "false_positive": 0}
    for e in events:
        sev_dist[e.risk_level] = sev_dist.get(e.risk_level, 0) + 1
        rev_dist[e.review_status] = rev_dist.get(e.review_status, 0) + 1

    # PET & TTC histograms
    pet_bins = [
        {"bin": "0.0s (Sim)", "count": 0},
        {"bin": "0-0.8s", "count": 0},
        {"bin": "0.8-1.5s", "count": 0},
        {"bin": "1.5-2.5s", "count": 0},
        {"bin": "2.5-4.0s", "count": 0},
        {"bin": ">4.0s", "count": 0},
    ]
    for e in events:
        if e.simultaneous_occupancy:
            pet_bins[0]["count"] += 1
        elif e.pet_sec is not None:
            p = e.pet_sec
            if p <= 0.8:
                pet_bins[1]["count"] += 1
            elif p <= 1.5:
                pet_bins[2]["count"] += 1
            elif p <= 2.5:
                pet_bins[3]["count"] += 1
            elif p <= 4.0:
                pet_bins[4]["count"] += 1
            else:
                pet_bins[5]["count"] += 1

    ttc_bins = [
        {"bin": "0-1.0s", "count": 0},
        {"bin": "1.0-1.5s", "count": 0},
        {"bin": "1.5-2.5s", "count": 0},
        {"bin": "2.5-4.0s", "count": 0},
        {"bin": ">4.0s", "count": 0},
    ]
    for e in events:
        if e.min_ttc_sec is not None:
            t = e.min_ttc_sec
            if t <= 1.0:
                ttc_bins[0]["count"] += 1
            elif t <= 1.5:
                ttc_bins[1]["count"] += 1
            elif t <= 2.5:
                ttc_bins[2]["count"] += 1
            elif t <= 4.0:
                ttc_bins[3]["count"] += 1
            else:
                ttc_bins[4]["count"] += 1

    # Location / Video comparison
    video_map = {v.id: v.original_name for v in db.query(Video).all()}
    loc_stats: Dict[str, Dict[str, Any]] = {}
    for j in jobs:
        vname = video_map.get(j.video_id, j.video_id)
        entry = loc_stats.setdefault(
            j.video_id,
            {
                "video_id": j.video_id,
                "location_name": vname,
                "source_type": j.source_type,
                "tracks": 0,
                "eligible_interactions": 0,
                "near_misses": 0,
                "critical": 0,
            },
        )
        entry["tracks"] += j.total_tracks
        entry["eligible_interactions"] += j.eligible_interactions
        entry["near_misses"] += j.near_miss_count
        entry["critical"] += j.critical_count

    for loc in loc_stats.values():
        elig = loc["eligible_interactions"]
        loc["rate_per_100"] = round((loc["near_misses"] / elig) * 100.0, 2) if elig > 0 else 0.0

    return {
        "source_filter": source_filter,
        "road_user_distribution": [{"class_name": k, "count": v} for k, v in user_dist.items()],
        "severity_breakdown": [{"level": k, "count": v} for k, v in sev_dist.items()],
        "review_counts": rev_dist,
        "pet_distribution": pet_bins,
        "ttc_distribution": ttc_bins,
        "location_comparisons": list(loc_stats.values()),
    }


@router.get("/reports")
def list_reports(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    reps = db.query(SafetyReport).order_by(SafetyReport.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "job_id": r.job_id,
            "title": r.title,
            "report_type": r.report_type,
            "download_url": f"/api/reports/{r.id}/download",
            "created_at": r.created_at,
        }
        for r in reps
    ]


@router.post("/reports/generate")
def generate_report_endpoint(payload: ReportGenerateRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    settings = get_settings()
    rep_id = f"rep_{uuid.uuid4().hex[:10]}"

    ev_q = _apply_source_filter(db.query(NearMissEvent), NearMissEvent.source_type, payload.source_filter)
    job_q = _apply_source_filter(
        db.query(AnalysisJob).filter(AnalysisJob.status == "completed"),
        AnalysisJob.source_type,
        payload.source_filter,
    )
    if payload.job_id:
        ev_q = ev_q.filter(NearMissEvent.job_id == payload.job_id)
        job_q = job_q.filter(AnalysisJob.id == payload.job_id)

    events = ev_q.order_by(NearMissEvent.peak_timestamp_sec.asc()).all()
    jobs = job_q.all()
    video_names = {v.id: v.original_name for v in db.query(Video).all()}

    event_dicts = [
        {
            "id": e.id,
            "video_id": e.video_id,
            "video_name": video_names.get(e.video_id, e.video_id),
            "source_type": e.source_type,
            "peak_timestamp_sec": e.peak_timestamp_sec,
            "role_a": e.role_a,
            "track_id_a": e.track_id_a,
            "role_b": e.role_b,
            "track_id_b": e.track_id_b,
            "conflict_zone_name": e.conflict_zone_name,
            "min_ttc_sec": e.min_ttc_sec,
            "t_cpa_sec": e.t_cpa_sec,
            "pet_sec": e.pet_sec,
            "simultaneous_occupancy": e.simultaneous_occupancy,
            "min_predicted_separation_m": e.min_predicted_separation_m,
            "min_observed_distance_m": e.min_observed_distance_m,
            "risk_level": e.risk_level,
            "confidence_score": e.confidence_score,
            "review_status": e.review_status,
            "explanation_text": e.explanation_text,
            "limitations_text": e.limitations_text,
            "evidence_image_path": e.evidence_image_path,
        }
        for e in events
    ]

    reports_dir = settings.outputs_dir / "reports"
    if payload.format == "csv":
        out_path = reports_dir / f"{rep_id}.csv"
        export_events_csv(event_dicts, out_path)
        summary_data = {"event_count": len(event_dicts)}
    else:
        out_path = reports_dir / f"{rep_id}.pdf"
        elig = sum(j.eligible_interactions for j in jobs)
        nm = sum(j.near_miss_count for j in jobs)
        summary_data = {
            "total_videos": len({j.video_id for j in jobs}),
            "total_tracks": sum(j.total_tracks for j in jobs),
            "pedestrians": sum(j.pedestrian_count for j in jobs),
            "two_wheelers": sum(j.two_wheeler_count for j in jobs),
            "total_events": len(events),
            "critical_events": sum(1 for e in events if e.risk_level == "Critical"),
            "confirmed_events": sum(1 for e in events if e.review_status == "confirmed"),
            "near_miss_rate_per_100": round((nm / elig) * 100.0, 2) if elig > 0 else 0.0,
            "real_events": sum(1 for e in events if e.source_type != "synthetic_demo"),
            "synthetic_events": sum(1 for e in events if e.source_type == "synthetic_demo"),
            "data_quality": {
                "calibrated_jobs": sum(1 for j in jobs if j.is_calibrated_run),
                "completed_jobs": len(jobs),
                "mean_confidence": round(
                    sum(float(json.loads(j.data_quality_json or "{}").get("mean_detection_confidence", 0.0)) for j in jobs)
                    / max(len(jobs), 1),
                    3,
                )
                if jobs
                else "N/A",
            },
        }
        hm_path = None
        for j in jobs:
            if j.heatmap_image_path and Path(j.heatmap_image_path).exists():
                hm_path = Path(j.heatmap_image_path)
                break
        build_safety_pdf_report(
            output_path=out_path,
            title=payload.title,
            summary=summary_data,
            events=event_dicts,
            heatmap_image_path=hm_path,
            source_filter=payload.source_filter,
        )

    rep = SafetyReport(
        id=rep_id,
        job_id=payload.job_id,
        title=payload.title,
        report_type=payload.format,
        file_path=str(out_path),
        summary_json=json.dumps(summary_data),
    )
    db.add(rep)
    db.commit()
    return {
        "id": rep_id,
        "title": payload.title,
        "report_type": payload.format,
        "download_url": f"/api/reports/{rep_id}/download",
        "created_at": rep.created_at,
    }


@router.get("/reports/{report_id}/download")
def download_report(report_id: str, db: Session = Depends(get_db)):
    rep = db.get(SafetyReport, report_id)
    if not rep or not Path(rep.file_path).exists():
        raise HTTPException(status_code=404, detail="Report file not found.")
    media = "application/pdf" if rep.report_type == "pdf" else "text/csv"
    ext = "pdf" if rep.report_type == "pdf" else "csv"
    return FileResponse(rep.file_path, media_type=media, filename=f"{rep.id}.{ext}")
