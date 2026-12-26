from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CalibrationCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    description: Optional[str] = None
    video_id: Optional[str] = None
    image_points: List[List[float]] = Field(..., min_length=4)
    world_points: List[List[float]] = Field(..., min_length=4)
    road_regions: List[Dict[str, Any]] = Field(default_factory=list)
    conflict_zones: List[Dict[str, Any]] = Field(default_factory=list)


class CalibrationValidateRequest(BaseModel):
    image_points: List[List[float]]
    world_points: List[List[float]]


class CalibrationResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    video_id: Optional[str]
    image_points: List[List[float]]
    world_points: List[List[float]]
    homography_matrix: Optional[List[List[float]]]
    reprojection_error_m: Optional[float]
    reprojection_error_px: Optional[float]
    condition_number: Optional[float]
    is_valid: bool
    validation_message: str
    road_regions: List[Dict[str, Any]]
    conflict_zones: List[Dict[str, Any]]
    preview_url: Optional[str] = None
    created_at: datetime


class VideoResponse(BaseModel):
    id: str
    filename: str
    original_name: str
    source_type: str
    scenario_name: Optional[str]
    duration_sec: float
    fps: float
    width: int
    height: int
    frame_count: int
    file_size_bytes: int
    calibration_profile_id: Optional[str]
    video_url: str
    thumbnail_url: Optional[str]
    notes: Optional[str]
    created_at: datetime


class AnalysisStartRequest(BaseModel):
    video_id: str
    calibration_profile_id: Optional[str] = None
    confidence_threshold: float = Field(0.35, ge=0.1, le=0.95)
    sample_fps: float = Field(5.0, ge=0.5, le=30.0)
    inference_width: int = Field(640, ge=320, le=1280)
    use_onnx: bool = False
    detection_mode: str = Field("auto", pattern="^(auto|yolo|synthetic_truth)$")


class JobResponse(BaseModel):
    id: str
    video_id: str
    video_name: Optional[str] = None
    calibration_profile_id: Optional[str]
    source_type: str
    status: str
    progress_pct: float
    processed_frames: int
    total_sampled_frames: int
    confidence_threshold: float
    sample_fps: float
    inference_width: int
    use_onnx: bool
    is_calibrated_run: bool
    detection_mode: str
    annotated_video_url: Optional[str] = None
    heatmap_image_url: Optional[str] = None
    total_tracks: int
    pedestrian_count: int
    two_wheeler_count: int
    ambiguous_rider_count: int
    eligible_interactions: int
    near_miss_count: int
    critical_count: int
    processing_time_sec: Optional[float]
    effective_fps: Optional[float]
    peak_memory_mb: Optional[float]
    data_quality: Dict[str, Any]
    error_message: Optional[str]
    created_at: datetime
    started_at: Optional[datetime]
    completed_at: Optional[datetime]


class EventResponse(BaseModel):
    id: str
    job_id: str
    video_id: str
    video_name: Optional[str] = None
    source_type: str
    start_timestamp_sec: float
    peak_timestamp_sec: float
    end_timestamp_sec: float
    track_id_a: int
    track_id_b: int
    role_a: str
    role_b: str
    conflict_zone_id: Optional[str]
    conflict_zone_name: Optional[str]
    min_ttc_sec: Optional[float]
    t_cpa_sec: Optional[float]
    pet_sec: Optional[float]
    simultaneous_occupancy: bool
    min_predicted_separation_m: Optional[float]
    min_observed_distance_m: Optional[float]
    min_pixel_distance: float
    world_x: Optional[float]
    world_y: Optional[float]
    image_u: float
    image_v: float
    risk_level: str
    confidence_score: float
    limitations_text: str
    explanation_text: str
    evidence_image_url: Optional[str] = None
    evidence_clip_url: Optional[str] = None
    review_status: str
    created_at: datetime


class EventReviewRequest(BaseModel):
    status: str = Field(..., pattern="^(confirmed|rejected|false_positive|unreviewed)$")
    reviewer_name: str = Field("Safety Analyst", min_length=1, max_length=120)
    notes: str = Field("", max_length=2000)


class SimulationRequest(BaseModel):
    job_id: str
    event_id: Optional[str] = None
    name: str = Field("Counterfactual Safety Check", min_length=2, max_length=160)
    speed_scale_factor: float = Field(0.75, ge=0.35, le=1.5)
    pedestrian_time_shift_sec: float = Field(0.0, ge=-10.0, le=10.0)
    crossing_shift_m: float = Field(0.0, ge=-15.0, le=15.0)
    interaction_gap_delta_sec: float = Field(0.0, ge=-10.0, le=10.0)


class ReportGenerateRequest(BaseModel):
    job_id: Optional[str] = None
    source_filter: str = Field("all", pattern="^(all|real|synthetic_demo)$")
    title: str = Field("DRISHTI Road Safety Near-Miss Assessment Report", min_length=3, max_length=200)
    format: str = Field("pdf", pattern="^(pdf|csv)$")


class SettingsUpdateRequest(BaseModel):
    confidence_threshold: Optional[float] = Field(None, ge=0.1, le=0.95)
    sample_fps: Optional[float] = Field(None, ge=0.5, le=30.0)
    inference_width: Optional[int] = Field(None, ge=320, le=1280)
    use_onnx: Optional[bool] = None
    data_retention_days: Optional[int] = Field(None, ge=1, le=365)
    critical_ttc_sec: Optional[float] = Field(None, ge=0.2, le=5.0)
    high_ttc_sec: Optional[float] = Field(None, ge=0.3, le=6.0)
    moderate_ttc_sec: Optional[float] = Field(None, ge=0.5, le=8.0)
    low_ttc_sec: Optional[float] = Field(None, ge=0.5, le=10.0)
    critical_pet_sec: Optional[float] = Field(None, ge=0.2, le=5.0)
    high_pet_sec: Optional[float] = Field(None, ge=0.3, le=6.0)
    moderate_pet_sec: Optional[float] = Field(None, ge=0.5, le=8.0)
    low_pet_sec: Optional[float] = Field(None, ge=0.5, le=10.0)
