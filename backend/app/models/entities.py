from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CalibrationProfile(Base):
    __tablename__ = "calibration_profiles"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    video_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    image_points_json: Mapped[str] = mapped_column(Text, nullable=False)
    world_points_json: Mapped[str] = mapped_column(Text, nullable=False)
    homography_matrix_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reprojection_error_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reprojection_error_px: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    condition_number: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_valid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    validation_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    road_regions_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    preview_image_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    conflict_zones: Mapped[list["ConflictZone"]] = relationship(
        back_populates="calibration_profile",
        cascade="all, delete-orphan",
    )


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    thumbnail_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), default="real_upload", nullable=False)
    scenario_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    ground_truth_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    calibration_profile_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("calibration_profiles.id", ondelete="SET NULL"), nullable=True
    )
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    jobs: Mapped[list["AnalysisJob"]] = relationship(back_populates="video", cascade="all, delete-orphan")


class ConflictZone(Base):
    __tablename__ = "conflict_zones"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    calibration_profile_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("calibration_profiles.id", ondelete="CASCADE"), nullable=True
    )
    video_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("videos.id", ondelete="CASCADE"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    zone_type: Mapped[str] = mapped_column(String(48), default="pedestrian_crossing", nullable=False)
    polygon_px_json: Mapped[str] = mapped_column(Text, nullable=False)
    polygon_world_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    calibration_profile: Mapped[Optional["CalibrationProfile"]] = relationship(back_populates="conflict_zones")


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    video_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
    )
    calibration_profile_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("calibration_profiles.id", ondelete="SET NULL"), nullable=True
    )
    source_type: Mapped[str] = mapped_column(String(32), default="real_upload", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    progress_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    processed_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_sampled_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    confidence_threshold: Mapped[float] = mapped_column(Float, default=0.35, nullable=False)
    sample_fps: Mapped[float] = mapped_column(Float, default=5.0, nullable=False)
    inference_width: Mapped[int] = mapped_column(Integer, default=640, nullable=False)
    use_onnx: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_calibrated_run: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    detection_mode: Mapped[str] = mapped_column(String(32), default="yolo", nullable=False)

    annotated_video_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    heatmap_image_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    total_tracks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pedestrian_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    two_wheeler_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    ambiguous_rider_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    eligible_interactions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    near_miss_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    critical_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    processing_time_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    effective_fps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    peak_memory_mb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    data_quality_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    video: Mapped["Video"] = relationship(back_populates="jobs")
    tracked_objects: Mapped[list["TrackedObject"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )
    events: Mapped[list["NearMissEvent"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class TrackedObject(Base):
    __tablename__ = "tracked_objects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analysis_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    object_class: Mapped[str] = mapped_column(String(48), nullable=False)
    raw_class: Mapped[str] = mapped_column(String(48), nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    rider_association_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    uncertainty_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    associated_vehicle_track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    first_timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    last_timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    observation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    predicted_point_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    mean_speed_mps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_speed_mps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    job: Mapped["AnalysisJob"] = relationship(back_populates="tracked_objects")
    trajectory_points: Mapped[list["TrajectoryPoint"]] = relationship(
        back_populates="tracked_object", cascade="all, delete-orphan"
    )


class TrajectoryPoint(Base):
    __tablename__ = "trajectory_points"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analysis_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    tracked_object_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tracked_objects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)
    ground_u: Mapped[float] = mapped_column(Float, nullable=False)
    ground_v: Mapped[float] = mapped_column(Float, nullable=False)
    world_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    world_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    vx_mps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    vy_mps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    speed_mps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    speed_px_per_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    heading_deg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    is_predicted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    tracked_object: Mapped["TrackedObject"] = relationship(back_populates="trajectory_points")


class NearMissEvent(Base):
    __tablename__ = "near_miss_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analysis_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    video_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_type: Mapped[str] = mapped_column(String(32), default="real_upload", nullable=False)
    start_timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    peak_timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    end_timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    track_id_a: Mapped[int] = mapped_column(Integer, nullable=False)
    track_id_b: Mapped[int] = mapped_column(Integer, nullable=False)
    role_a: Mapped[str] = mapped_column(String(48), nullable=False)
    role_b: Mapped[str] = mapped_column(String(48), nullable=False)
    conflict_zone_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    conflict_zone_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)

    min_ttc_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    t_cpa_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pet_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    simultaneous_occupancy: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    min_predicted_separation_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    min_observed_distance_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    min_pixel_distance: Mapped[float] = mapped_column(Float, nullable=False)

    world_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    world_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    image_u: Mapped[float] = mapped_column(Float, nullable=False)
    image_v: Mapped[float] = mapped_column(Float, nullable=False)

    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    limitations_text: Mapped[str] = mapped_column(Text, nullable=False)
    explanation_text: Mapped[str] = mapped_column(Text, nullable=False)

    evidence_image_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evidence_clip_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    review_status: Mapped[str] = mapped_column(String(32), default="unreviewed", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    job: Mapped["AnalysisJob"] = relationship(back_populates="events")
    reviews: Mapped[list["EventReview"]] = relationship(
        back_populates="event", cascade="all, delete-orphan"
    )


class EventReview(Base):
    __tablename__ = "event_reviews"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("near_miss_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    reviewer_name: Mapped[str] = mapped_column(String(120), default="Safety Analyst", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    event: Mapped["NearMissEvent"] = relationship(back_populates="reviews")


class SimulationScenario(Base):
    __tablename__ = "simulation_scenarios"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("analysis_jobs.id", ondelete="SET NULL"), nullable=True
    )
    event_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("near_miss_events.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    speed_scale_factor: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    pedestrian_time_shift_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    crossing_shift_m: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    interaction_gap_delta_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    original_metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    simulated_metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    assumptions_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SafetyReport(Base):
    __tablename__ = "safety_reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("analysis_jobs.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    report_type: Mapped[str] = mapped_column(String(16), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    summary_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SystemSetting(Base):
    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(120), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
