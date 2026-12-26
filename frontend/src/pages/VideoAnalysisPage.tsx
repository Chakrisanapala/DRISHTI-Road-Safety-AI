import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Download,
  Play,
  SlidersHorizontal,
  Square,
  Upload,
  Video as VideoIcon,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  CalibrationProfileItem,
  JobItem,
  NearMissEventItem,
  SourceFilter,
  TrackSummary,
  VideoItem,
} from '../types/drishti';
import { RiskBadge, SourceBadge } from '../components/Badges';

interface Props {
  sourceFilter: SourceFilter;
  onNavigate: (page: string, context?: { eventId?: string; jobId?: string }) => void;
}

export const VideoAnalysisPage: React.FC<Props> = ({ sourceFilter, onNavigate }) => {
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [calibrations, setCalibrations] = useState<CalibrationProfileItem[]>([]);
  const [jobs, setJobs] = useState<JobItem[]>([]);
  const [selectedVideoId, setSelectedVideoId] = useState<string>('');
  const [selectedCalId, setSelectedCalId] = useState<string>('');
  const [confThresh, setConfThresh] = useState<number>(0.35);
  const [sampleFps, setSampleFps] = useState<number>(5);
  const [inferenceWidth, setInferenceWidth] = useState<number>(640);
  const [useOnnx, setUseOnnx] = useState<boolean>(false);
  const [detectionMode, setDetectionMode] = useState<'auto' | 'yolo' | 'synthetic_truth'>('auto');

  const [activeJob, setActiveJob] = useState<JobItem | null>(null);
  const [tracks, setTracks] = useState<TrackSummary[]>([]);
  const [events, setEvents] = useState<NearMissEventItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const refreshLists = async () => {
    const [vids, cals, jobList] = await Promise.all([
      api.listVideos(sourceFilter),
      api.listCalibrations(),
      api.listJobs(sourceFilter),
    ]);
    setVideos(vids);
    setCalibrations(cals);
    setJobs(jobList);
    if (!selectedVideoId && vids.length > 0) {
      setSelectedVideoId(vids[0].id);
      setSelectedCalId(vids[0].calibration_profile_id || '');
    }
    if (!activeJob && jobList.length > 0) {
      const done = jobList.find((j) => j.status === 'completed') || jobList[0];
      setActiveJob(done);
    }
  };

  useEffect(() => {
    void refreshLists().catch((e) => setError(e instanceof Error ? e.message : 'Load error'));
  }, [sourceFilter]);

  useEffect(() => {
    if (!activeJob) return;
    if (activeJob.status === 'queued' || activeJob.status === 'running') {
      const timer = setInterval(async () => {
        try {
          const updated = await api.getJob(activeJob.id);
          setActiveJob(updated);
          if (updated.status === 'completed' || updated.status === 'failed' || updated.status === 'cancelled') {
            clearInterval(timer);
            void refreshLists();
          }
        } catch {
          clearInterval(timer);
        }
      }, 900);
      return () => clearInterval(timer);
    } else if (activeJob.status === 'completed') {
      void Promise.all([
        api.getJobTracks(activeJob.id).then((res) => setTracks(res.tracks)),
        api.listEvents({ job_id: activeJob.id, source_filter: 'all' }).then(setEvents),
      ]).catch(() => undefined);
    }
  }, [activeJob?.id, activeJob?.status]);

  const selectedVideo = videos.find((v) => v.id === selectedVideoId) || null;

  const handleFileUpload = async (file: File) => {
    try {
      setUploading(true);
      setError(null);
      const vid = await api.uploadVideo(file, 'real_upload', selectedCalId || undefined);
      await refreshLists();
      setSelectedVideoId(vid.id);
      setSelectedCalId(vid.calibration_profile_id || '');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Video upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleStartAnalysis = async () => {
    if (!selectedVideoId) return;
    try {
      setError(null);
      setTracks([]);
      setEvents([]);
      const job = await api.startJob({
        video_id: selectedVideoId,
        calibration_profile_id: selectedCalId || null,
        confidence_threshold: confThresh,
        sample_fps: sampleFps,
        inference_width: inferenceWidth,
        use_onnx: useOnnx,
        detection_mode: detectionMode,
      });
      setActiveJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start analysis');
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    try {
      await api.cancelJob(activeJob.id);
      const updated = await api.getJob(activeJob.id);
      setActiveJob(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to cancel job');
    }
  };

  const drawLiveOverlay = () => {
    const vidEl = videoRef.current;
    const canvas = canvasRef.current;
    if (!vidEl || !canvas || !activeJob || !showOverlay) {
      if (canvas) {
        const ctx = canvas.getContext('2d');
        ctx?.clearRect(0, 0, canvas.width, canvas.height);
      }
      return;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const vidMeta = videos.find((v) => v.id === activeJob.video_id);
    const natW = vidEl.videoWidth || vidMeta?.width || 1280;
    const natH = vidEl.videoHeight || vidMeta?.height || 720;
    if (canvas.width !== canvas.clientWidth || canvas.height !== canvas.clientHeight) {
      canvas.width = canvas.clientWidth || 640;
      canvas.height = canvas.clientHeight || 360;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const sx = canvas.width / natW;
    const sy = canvas.height / natH;
    const t = vidEl.currentTime;

    tracks.forEach((trk) => {
      const trail = trk.points.filter((p) => p.timestamp_sec <= t + 0.12 && p.timestamp_sec >= t - 2.5);
      if (trail.length === 0) return;

      const latest = trail[trail.length - 1];
      if (Math.abs(latest.timestamp_sec - t) > 0.6) return;

      const isPed = trk.object_class === 'pedestrian';
      const color = isPed ? '#2563EB' : trk.object_class.includes('ambiguous') ? '#D97706' : '#0D9488';

      // Trajectory tail
      if (trail.length >= 2) {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        trail.forEach((pt, idx) => {
          const px = pt.ground_u * sx;
          const py = pt.ground_v * sy;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }

      // Ground contact dot
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(latest.ground_u * sx, latest.ground_v * sy, 4, 0, Math.PI * 2);
      ctx.fill();
    });
  };

  return (
    <div className="space-y-6">
      {error && (
        <div className="panel-card p-4 bg-red-50 border-red-200 text-red-800 text-sm flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Upload + Video & Settings */}
        <div className="lg:col-span-5 space-y-5">
          {/* Drag-and-drop Upload */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void handleFileUpload(f);
            }}
            className={`panel-card p-5 border-2 border-dashed transition text-center ${
              dragOver ? 'border-blue-500 bg-blue-50/50' : 'border-slate-300'
            }`}
          >
            <Upload className="w-7 h-7 text-blue-600 mx-auto mb-2" />
            <div className="text-sm font-semibold text-slate-900">
              {uploading ? 'Validating & extracting metadata...' : 'Drop MP4, AVI, MOV, or WEBM traffic video'}
            </div>
            <p className="text-xs text-slate-500 mt-1">Processed locally on CPU. Max 250 MB.</p>
            <label className="mt-3 inline-block px-4 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-medium cursor-pointer">
              Choose Video File
              <input
                type="file"
                accept=".mp4,.avi,.mov,.webm,.mkv,.ogv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleFileUpload(f);
                }}
              />
            </label>
          </div>

          {/* Select Video & Configuration */}
          <div className="panel-card p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4 text-teal-600" />
                Analysis Configuration
              </h3>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Target Video</label>
              <select
                value={selectedVideoId}
                onChange={(e) => {
                  const vid = videos.find((v) => v.id === e.target.value);
                  setSelectedVideoId(e.target.value);
                  setSelectedCalId(vid?.calibration_profile_id || '');
                }}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white"
              >
                <option value="">Select a video...</option>
                {videos.map((v) => (
                  <option key={v.id} value={v.id}>
                    [{v.source_type === 'synthetic_demo' ? 'Synthetic' : 'Real'}] {v.original_name} ({v.duration_sec}s)
                  </option>
                ))}
              </select>
            </div>

            {selectedVideo && (
              <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 flex items-center gap-3">
                {selectedVideo.thumbnail_url ? (
                  <img
                    src={selectedVideo.thumbnail_url}
                    alt={selectedVideo.original_name}
                    className="w-24 h-14 object-cover rounded border border-slate-200"
                  />
                ) : (
                  <div className="w-24 h-14 bg-slate-200 rounded flex items-center justify-center">
                    <VideoIcon className="w-5 h-5 text-slate-500" />
                  </div>
                )}
                <div className="text-xs text-slate-600 space-y-0.5">
                  <div className="font-semibold text-slate-900 flex items-center gap-2">
                    <span className="truncate max-w-[180px]">{selectedVideo.original_name}</span>
                    <SourceBadge sourceType={selectedVideo.source_type} />
                  </div>
                  <div>
                    {selectedVideo.width}x{selectedVideo.height} · {selectedVideo.fps} FPS · {selectedVideo.duration_sec}s
                  </div>
                </div>
              </div>
            )}

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Camera Calibration Profile</label>
              <select
                value={selectedCalId}
                onChange={(e) => setSelectedCalId(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white"
              >
                <option value="">Uncalibrated Mode (Pixel visualization only)</option>
                {calibrations
                  .filter((c) => c.is_valid)
                  .map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name} (RMS {c.reprojection_error_m?.toFixed(2)}m)
                    </option>
                  ))}
              </select>
              {!selectedCalId && (
                <p className="text-[11px] text-amber-700 mt-1">
                  Uncalibrated mode: physical speeds, metres, TTC, and PET will be withheld.
                </p>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Confidence ({confThresh.toFixed(2)})
                </label>
                <input
                  type="range"
                  min={0.15}
                  max={0.85}
                  step={0.05}
                  value={confThresh}
                  onChange={(e) => setConfThresh(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Sample FPS ({sampleFps} fps)
                </label>
                <input
                  type="range"
                  min={2}
                  max={15}
                  step={1}
                  value={sampleFps}
                  onChange={(e) => setSampleFps(parseInt(e.target.value, 10))}
                  className="w-full accent-teal-600"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Inference Size</label>
                <select
                  value={inferenceWidth}
                  onChange={(e) => setInferenceWidth(parseInt(e.target.value, 10))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs bg-white"
                >
                  <option value={480}>480 px (Fast CPU)</option>
                  <option value={640}>640 px (Balanced)</option>
                  <option value={960}>960 px (High Detail)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Detection Source</label>
                <select
                  value={detectionMode}
                  onChange={(e) => setDetectionMode(e.target.value as 'auto' | 'yolo' | 'synthetic_truth')}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs bg-white"
                >
                  <option value="auto">Auto (YOLO for Real / Truth for Demo)</option>
                  <option value="yolo">Force YOLO11n Inference</option>
                  <option value="synthetic_truth">Synthetic Ground-Truth Detections</option>
                </select>
              </div>
            </div>

            <label className="flex items-center gap-2 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={useOnnx}
                onChange={(e) => setUseOnnx(e.target.checked)}
                className="rounded border-slate-300 text-blue-600"
              />
              Enable ONNX Runtime CPU acceleration (exports `yolo11n.onnx` if needed)
            </label>

            <div className="flex gap-2 pt-1">
              <button
                onClick={() => void handleStartAnalysis()}
                disabled={!selectedVideoId || activeJob?.status === 'running' || activeJob?.status === 'queued'}
                className="flex-1 py-2.5 px-4 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-sm font-semibold inline-flex items-center justify-center gap-2 disabled:opacity-50"
              >
                <Play className="w-4 h-4" />
                Start Video Analysis
              </button>
              {(activeJob?.status === 'running' || activeJob?.status === 'queued') && (
                <button
                  onClick={() => void handleCancel()}
                  className="py-2.5 px-4 rounded-lg bg-red-600 hover:bg-red-700 text-white text-sm font-semibold inline-flex items-center gap-1.5"
                >
                  <Square className="w-4 h-4" />
                  Cancel
                </button>
              )}
            </div>
          </div>

          {/* Job History Selector */}
          <div className="panel-card p-4">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">
              Recent Analysis Jobs
            </h4>
            <div className="space-y-1.5 max-h-52 overflow-y-auto">
              {jobs.map((j) => (
                <button
                  key={j.id}
                  onClick={() => setActiveJob(j)}
                  className={`w-full text-left px-3 py-2 rounded-lg text-xs border transition flex items-center justify-between ${
                    activeJob?.id === j.id
                      ? 'bg-blue-50 border-blue-300 text-slate-900'
                      : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-700'
                  }`}
                >
                  <span className="truncate max-w-[190px] font-medium">{j.video_name || j.video_id}</span>
                  <span className="font-mono text-[11px] uppercase">{j.status}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Progress, Annotated Playback, Canvas Overlay & Conflicts */}
        <div className="lg:col-span-7 space-y-5">
          {activeJob ? (
            <>
              <div className="panel-card p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      {activeJob.video_name || activeJob.video_id}
                    </h3>
                    <div className="text-xs text-slate-500 mt-0.5 flex items-center gap-2 flex-wrap">
                      <span>Job: {activeJob.id}</span>
                      <span>· Mode: {activeJob.detection_mode}</span>
                      <span>· {activeJob.is_calibrated_run ? 'Calibrated (Metric)' : 'Uncalibrated (Pixel)'}</span>
                      {activeJob.effective_fps && <span>· {activeJob.effective_fps} sampled fps</span>}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <label className="text-xs text-slate-600 flex items-center gap-1.5 mr-2">
                      <input
                        type="checkbox"
                        checked={showOverlay}
                        onChange={(e) => {
                          setShowOverlay(e.target.checked);
                          setTimeout(drawLiveOverlay, 20);
                        }}
                      />
                      Live Trajectory Canvas
                    </label>
                    {activeJob.annotated_video_url && (
                      <a
                        href={activeJob.annotated_video_url}
                        download={`${activeJob.id}_annotated.mp4`}
                        className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium inline-flex items-center gap-1.5"
                      >
                        <Download className="w-3.5 h-3.5 text-teal-600" />
                        Export Annotated MP4
                      </a>
                    )}
                  </div>
                </div>

                {/* Progress Bar */}
                {(activeJob.status === 'running' || activeJob.status === 'queued') && (
                  <div className="mb-4">
                    <div className="flex justify-between text-xs text-slate-600 mb-1">
                      <span>Processing frames ({activeJob.processed_frames} / {activeJob.total_sampled_frames || '?'})</span>
                      <span>{activeJob.progress_pct.toFixed(0)}%</span>
                    </div>
                    <div className="w-full h-2.5 bg-slate-200 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-teal-600 transition-all duration-300"
                        style={{ width: `${Math.max(4, activeJob.progress_pct)}%` }}
                      />
                    </div>
                  </div>
                )}

                {activeJob.status === 'failed' && (
                  <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-800 mb-4">
                    Job failed: {activeJob.error_message || 'Unknown processing error'}
                  </div>
                )}

                {/* Video Player + Synchronized Trajectory Canvas */}
                <div className="relative rounded-lg overflow-hidden bg-slate-950 aspect-video">
                  {activeJob.annotated_video_url ? (
                    <video
                      ref={videoRef}
                      key={activeJob.annotated_video_url}
                      src={activeJob.annotated_video_url}
                      controls
                      onTimeUpdate={drawLiveOverlay}
                      className="w-full h-full object-contain"
                    />
                  ) : selectedVideo?.video_url ? (
                    <video
                      ref={videoRef}
                      key={selectedVideo.video_url}
                      src={selectedVideo.video_url}
                      controls
                      className="w-full h-full object-contain"
                    />
                  ) : null}
                  <canvas
                    ref={canvasRef}
                    className="pointer-events-none absolute inset-0 w-full h-full"
                  />
                </div>

                {/* Summary metrics bar */}
                {activeJob.status === 'completed' && (
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 mt-4 text-center">
                    <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                      <div className="text-[11px] text-slate-500">Tracked Objects</div>
                      <div className="text-lg font-bold text-slate-900">{activeJob.total_tracks}</div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                      <div className="text-[11px] text-slate-500">Pedestrians</div>
                      <div className="text-lg font-bold text-blue-700">{activeJob.pedestrian_count}</div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                      <div className="text-[11px] text-slate-500">Two-Wheelers</div>
                      <div className="text-lg font-bold text-teal-700">{activeJob.two_wheeler_count}</div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                      <div className="text-[11px] text-slate-500">Near-Misses</div>
                      <div className="text-lg font-bold text-amber-700">{activeJob.near_miss_count}</div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                      <div className="text-[11px] text-slate-500">Critical</div>
                      <div className="text-lg font-bold text-red-700">{activeJob.critical_count}</div>
                    </div>
                  </div>
                )}
              </div>

              {/* Potential Conflict Indicators */}
              <div className="panel-card p-5">
                <div className="flex items-center justify-between mb-3">
                  <h4 className="text-sm font-semibold text-slate-900">
                    Potential Conflict Indicators ({events.length})
                  </h4>
                  {activeJob.status === 'completed' && (
                    <button
                      onClick={() => onNavigate('heatmap', { jobId: activeJob.id })}
                      className="text-xs font-medium text-teal-700 hover:underline"
                    >
                      View Spatial Heatmap →
                    </button>
                  )}
                </div>
                {events.length === 0 ? (
                  <p className="text-xs text-slate-500 py-4 text-center">
                    No surrogate conflict events triggered above threshold for this job.
                  </p>
                ) : (
                  <div className="space-y-2.5">
                    {events.map((ev) => (
                      <div
                        key={ev.id}
                        className="p-3 rounded-lg border border-slate-200 hover:border-blue-300 flex items-start justify-between gap-3"
                      >
                        <div>
                          <div className="flex items-center gap-2">
                            <RiskBadge level={ev.risk_level} />
                            <span className="text-xs font-mono text-slate-600">
                              {ev.start_timestamp_sec.toFixed(1)}s–{ev.end_timestamp_sec.toFixed(1)}s
                            </span>
                            <span className="text-xs text-slate-500">
                              #{ev.track_id_a} ({ev.role_a}) vs #{ev.track_id_b} ({ev.role_b})
                            </span>
                          </div>
                          <p className="text-xs text-slate-700 mt-1">{ev.explanation_text}</p>
                        </div>
                        <button
                          onClick={() => onNavigate('events', { eventId: ev.id })}
                          className="px-2.5 py-1 rounded border border-slate-300 text-xs font-medium hover:bg-slate-50 shrink-0"
                        >
                          Inspect
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="panel-card p-12 text-center text-slate-500 text-sm">
              Select a video and start analysis to inspect object tracks, trajectories, and surrogate safety conflicts.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
