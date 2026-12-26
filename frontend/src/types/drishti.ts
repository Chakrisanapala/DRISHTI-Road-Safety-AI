export type SourceFilter = 'all' | 'real' | 'synthetic_demo';

export interface VideoItem {
  id: string;
  filename: string;
  original_name: string;
  source_type: string;
  scenario_name: string | null;
  duration_sec: number;
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  file_size_bytes: number;
  calibration_profile_id: string | null;
  video_url: string;
  thumbnail_url: string | null;
  notes: string | null;
  created_at: string;
}

export interface ConflictZoneItem {
  id: string;
  name: string;
  zone_type: string;
  polygon_px: number[][];
  polygon_world: number[][] | null;
}

export interface CalibrationProfileItem {
  id: string;
  name: string;
  description: string | null;
  video_id: string | null;
  image_points: number[][];
  world_points: number[][];
  homography_matrix: number[][] | null;
  reprojection_error_m: number | null;
  reprojection_error_px: number | null;
  condition_number: number | null;
  is_valid: boolean;
  validation_message: string;
  road_regions: Array<{ name: string; polygon_px: number[][]; polygon_world?: number[][] }>;
  conflict_zones: ConflictZoneItem[];
  preview_url: string | null;
  created_at: string;
}

export interface JobItem {
  id: string;
  video_id: string;
  video_name: string | null;
  calibration_profile_id: string | null;
  source_type: string;
  status: 'queued' | 'running' | 'completed' | 'cancelled' | 'failed';
  progress_pct: number;
  processed_frames: number;
  total_sampled_frames: number;
  confidence_threshold: number;
  sample_fps: number;
  inference_width: number;
  use_onnx: boolean;
  is_calibrated_run: boolean;
  detection_mode: string;
  annotated_video_url: string | null;
  heatmap_image_url: string | null;
  total_tracks: number;
  pedestrian_count: number;
  two_wheeler_count: number;
  ambiguous_rider_count: number;
  eligible_interactions: number;
  near_miss_count: number;
  critical_count: number;
  processing_time_sec: number | null;
  effective_fps: number | null;
  peak_memory_mb: number | null;
  data_quality: Record<string, unknown>;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface NearMissEventItem {
  id: string;
  job_id: string;
  video_id: string;
  video_name: string | null;
  source_type: string;
  start_timestamp_sec: number;
  peak_timestamp_sec: number;
  end_timestamp_sec: number;
  track_id_a: number;
  track_id_b: number;
  role_a: string;
  role_b: string;
  conflict_zone_id: string | null;
  conflict_zone_name: string | null;
  min_ttc_sec: number | null;
  t_cpa_sec: number | null;
  pet_sec: number | null;
  simultaneous_occupancy: boolean;
  min_predicted_separation_m: number | null;
  min_observed_distance_m: number | null;
  min_pixel_distance: number;
  world_x: number | null;
  world_y: number | null;
  image_u: number;
  image_v: number;
  risk_level: string;
  confidence_score: number;
  limitations_text: string;
  explanation_text: string;
  evidence_image_url: string | null;
  evidence_clip_url: string | null;
  review_status: string;
  created_at: string;
}

export interface TrackPoint {
  frame_idx: number;
  timestamp_sec: number;
  bbox: number[];
  ground_u: number;
  ground_v: number;
  world_x: number | null;
  world_y: number | null;
  speed_mps: number | null;
  speed_px_per_sec: number;
  heading_deg: number | null;
  confidence: number;
  is_predicted: boolean;
}

export interface TrackSummary {
  track_id: number;
  object_class: string;
  raw_class: string;
  mean_confidence: number;
  rider_association_score: number | null;
  uncertainty_flag: boolean;
  associated_vehicle_track_id: number | null;
  mean_speed_mps: number | null;
  max_speed_mps: number | null;
  observation_count: number;
  predicted_point_count: number;
  points: TrackPoint[];
}

export interface DashboardOverview {
  source_filter: string;
  kpis: {
    total_videos_analysed: number;
    total_uploaded_videos: number;
    total_road_users_tracked: number;
    pedestrians_identified: number;
    two_wheelers_identified: number;
    potential_near_miss_events: number;
    critical_interactions: number;
    eligible_interactions: number;
    near_misses_per_100_eligible: number;
  };
  provenance_counts: {
    real_completed_jobs: number;
    synthetic_completed_jobs: number;
  };
  risk_distribution: Array<{ level: string; count: number }>;
  event_timeline: Array<{ bucket: string; total: number; critical: number; high: number }>;
  recent_events: NearMissEventItem[];
  processing_history: JobItem[];
  data_quality: {
    calibrated_jobs: number;
    uncalibrated_jobs: number;
    mean_confidence: number | null;
    mean_occlusion_prediction_ratio: number | null;
    ambiguous_rider_tracks: number;
  };
}
