import type {
  CalibrationProfileItem,
  DashboardOverview,
  JobItem,
  NearMissEventItem,
  SourceFilter,
  TrackSummary,
  VideoItem,
} from '../types/drishti';

const API_BASE = '/api';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      msg = data.detail || data.message || msg;
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOverview: (sourceFilter: SourceFilter) =>
    request<DashboardOverview>(`/dashboard/overview?source_filter=${sourceFilter}`),

  listVideos: (sourceFilter: SourceFilter = 'all') =>
    request<VideoItem[]>(`/videos?source_filter=${sourceFilter}`),

  uploadVideo: async (
    file: File,
    sourceType: string = 'real_upload',
    calibrationProfileId?: string,
    notes?: string
  ): Promise<VideoItem> => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('source_type', sourceType);
    if (calibrationProfileId) fd.append('calibration_profile_id', calibrationProfileId);
    if (notes) fd.append('notes', notes);
    return request<VideoItem>('/videos/upload', { method: 'POST', body: fd });
  },

  generateSyntheticSuite: (autoAnalyze: boolean = true) =>
    request<{ scenarios_generated: number; video_ids: string[]; analyzed_job_ids: string[] }>(
      `/videos/generate-synthetic-suite?auto_analyze=${autoAnalyze}`,
      { method: 'POST' }
    ),

  deleteVideo: (videoId: string) =>
    request<{ deleted: string }>(`/videos/${videoId}`, { method: 'DELETE' }),

  listCalibrations: () => request<CalibrationProfileItem[]>('/calibrations'),

  validateCalibration: (image_points: number[][], world_points: number[][]) =>
    request<{
      is_valid: boolean;
      homography_matrix: number[][] | null;
      reprojection_error_m: number | null;
      reprojection_error_px: number | null;
      condition_number: number | null;
      validation_message: string;
    }>('/calibrations/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_points, world_points }),
    }),

  createCalibration: (payload: {
    name: string;
    description?: string;
    video_id?: string;
    image_points: number[][];
    world_points: number[][];
    road_regions: Array<{ name: string; polygon_px: number[][] }>;
    conflict_zones: Array<{ name: string; zone_type: string; polygon_px: number[][] }>;
  }) =>
    request<CalibrationProfileItem>('/calibrations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  renderCalibrationPreview: (calId: string, videoId?: string) =>
    request<{ preview_url: string }>(
      `/calibrations/${calId}/preview${videoId ? `?video_id=${videoId}` : ''}`,
      { method: 'POST' }
    ),

  deleteCalibration: (calId: string) =>
    request<{ deleted: string }>(`/calibrations/${calId}`, { method: 'DELETE' }),

  listJobs: (sourceFilter: SourceFilter = 'all') =>
    request<JobItem[]>(`/jobs?source_filter=${sourceFilter}`),

  startJob: (payload: {
    video_id: string;
    calibration_profile_id?: string | null;
    confidence_threshold: number;
    sample_fps: number;
    inference_width: number;
    use_onnx: boolean;
    detection_mode: string;
  }) =>
    request<JobItem>('/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getJob: (jobId: string) => request<JobItem>(`/jobs/${jobId}`),

  cancelJob: (jobId: string) =>
    request<{ id: string; status: string }>(`/jobs/${jobId}/cancel`, { method: 'POST' }),

  deleteJob: (jobId: string) =>
    request<{ deleted: string }>(`/jobs/${jobId}`, { method: 'DELETE' }),

  getJobTracks: (jobId: string) =>
    request<{ job_id: string; is_calibrated: boolean; tracks: TrackSummary[] }>(`/jobs/${jobId}/tracks`),

  listEvents: (params: {
    q?: string;
    risk_level?: string;
    road_user?: string;
    review_status?: string;
    source_filter?: SourceFilter;
    job_id?: string;
  }) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v && v !== 'all') sp.set(k, v);
    });
    if (params.source_filter) sp.set('source_filter', params.source_filter);
    return request<NearMissEventItem[]>(`/events?${sp.toString()}`);
  },

  getEventDetail: (eventId: string) =>
    request<{
      event: NearMissEventItem;
      video: VideoItem | null;
      reviews: Array<{ id: string; status: string; reviewer_name: string; notes: string; created_at: string }>;
      trajectories: {
        track_a: Array<{ t: number; u: number; v: number; x: number | null; y: number | null; speed_mps: number | null; bbox: number[] }>;
        track_b: Array<{ t: number; u: number; v: number; x: number | null; y: number | null; speed_mps: number | null; bbox: number[] }>;
      };
    }>(`/events/${eventId}`),

  reviewEvent: (eventId: string, status: string, reviewer_name: string, notes: string) =>
    request<{ event_id: string; review_status: string; review_id: string }>(`/events/${eventId}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status, reviewer_name, notes }),
    }),

  getHeatmap: (jobId: string, severity: string = 'all') =>
    request<{
      job_id: string;
      video_id: string;
      video_name: string;
      source_type: string;
      is_calibrated: boolean;
      background_url: string | null;
      heatmap_overlay_url: string | null;
      conflict_zones: Array<{ id: string; name: string; polygon_px: number[][] }>;
      events: Array<{ id: string; image_u: number; image_v: number; risk_level: string }>;
      grid_cols: number;
      grid_rows: number;
      frame_width: number;
      frame_height: number;
      min_exposure_for_rate: number;
      conflict_weight_grid: number[][];
      conflict_count_grid: number[][];
      exposure_grid: number[][];
      normalized_rate_grid: number[][];
      zone_stats: Array<{
        zone_id: string;
        zone_name: string;
        total_conflicts: number;
        critical_count: number;
        high_count: number;
        exposure_observations: number;
        conflicts_per_100_observations: number | null;
      }>;
      top_hotspots: Array<{
        row: number;
        col: number;
        center_u: number;
        center_v: number;
        conflict_count: number;
        severity_weight: number;
        exposure_observations: number;
        exposure_normalized_rate: number | null;
      }>;
    }>(`/heatmap/${jobId}?severity=${encodeURIComponent(severity)}`),

  listSimulations: () =>
    request<
      Array<{
        id: string;
        job_id: string;
        name: string;
        speed_scale_factor: number;
        pedestrian_time_shift_sec: number;
        crossing_shift_m: number;
        interaction_gap_delta_sec: number;
        original: Record<string, unknown>;
        simulated: Record<string, unknown>;
        assumptions: string[];
        created_at: string;
      }>
    >('/simulations'),

  runSimulation: (payload: {
    job_id: string;
    event_id?: string;
    name: string;
    speed_scale_factor: number;
    pedestrian_time_shift_sec: number;
    crossing_shift_m: number;
    interaction_gap_delta_sec: number;
  }) =>
    request<Record<string, unknown>>('/simulations/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getAnalyticsSummary: (sourceFilter: SourceFilter) =>
    request<{
      source_filter: string;
      road_user_distribution: Array<{ class_name: string; count: number }>;
      severity_breakdown: Array<{ level: string; count: number }>;
      review_counts: Record<string, number>;
      pet_distribution: Array<{ bin: string; count: number }>;
      ttc_distribution: Array<{ bin: string; count: number }>;
      location_comparisons: Array<{
        video_id: string;
        location_name: string;
        source_type: string;
        tracks: number;
        eligible_interactions: number;
        near_misses: number;
        critical: number;
        rate_per_100: number;
      }>;
    }>(`/analytics/summary?source_filter=${sourceFilter}`),

  listReports: () =>
    request<Array<{ id: string; job_id: string | null; title: string; report_type: string; download_url: string; created_at: string }>>('/reports'),

  generateReport: (payload: { job_id?: string; source_filter: SourceFilter; title: string; format: 'pdf' | 'csv' }) =>
    request<{ id: string; title: string; report_type: string; download_url: string; created_at: string }>('/reports/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getSettings: () => request<Record<string, unknown>>('/settings'),

  updateSettings: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  cleanupRetention: () =>
    request<{ removed_jobs: number; retention_days: number }>('/settings/cleanup-retention', { method: 'POST' }),

  getDiagnostics: () => request<Record<string, unknown>>('/system/diagnostics'),
};
