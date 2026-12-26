import React, { useEffect, useState } from 'react';
import { CheckCircle2, Compass, Crosshair, RotateCcw, Save, Trash2, XCircle } from 'lucide-react';
import { api } from '../services/api';
import type { CalibrationProfileItem, SourceFilter, VideoItem } from '../types/drishti';

interface Props {
  sourceFilter: SourceFilter;
}

type DrawMode = 'points' | 'road' | 'crosswalk';

export const CalibrationStudioPage: React.FC<Props> = ({ sourceFilter }) => {
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [profiles, setProfiles] = useState<CalibrationProfileItem[]>([]);
  const [selectedVideoId, setSelectedVideoId] = useState<string>('');
  const [profileName, setProfileName] = useState('Intersection Ground Calibration');
  const [drawMode, setDrawMode] = useState<DrawMode>('points');

  const [imagePoints, setImagePoints] = useState<number[][]>([]);
  const [worldPoints, setWorldPoints] = useState<number[][]>([]);
  const [roadPoly, setRoadPoly] = useState<number[][]>([]);
  const [crosswalkPoly, setCrosswalkPoly] = useState<number[][]>([]);

  const [validation, setValidation] = useState<{
    is_valid: boolean;
    reprojection_error_m: number | null;
    reprojection_error_px: number | null;
    condition_number: number | null;
    validation_message: string;
  } | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const loadAll = async () => {
    const [vids, cals] = await Promise.all([api.listVideos(sourceFilter), api.listCalibrations()]);
    setVideos(vids);
    setProfiles(cals);
    if (!selectedVideoId && vids.length > 0) {
      setSelectedVideoId(vids[0].id);
    }
  };

  useEffect(() => {
    void loadAll().catch((e) => setError(e instanceof Error ? e.message : 'Failed to load calibration studio'));
  }, [sourceFilter]);

  const activeVideo = videos.find((v) => v.id === selectedVideoId) || null;
  const imgW = activeVideo?.width || 1280;
  const imgH = activeVideo?.height || 720;

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const u = Math.round(((e.clientX - rect.left) / rect.width) * imgW * 10) / 10;
    const v = Math.round(((e.clientY - rect.top) / rect.height) * imgH * 10) / 10;

    if (drawMode === 'points') {
      const defaults = [
        [0, 0],
        [24, 0],
        [24, 14],
        [0, 14],
      ];
      const nextWorld = defaults[imagePoints.length] || [imagePoints.length * 4, 0];
      setImagePoints((prev) => [...prev, [u, v]]);
      setWorldPoints((prev) => [...prev, nextWorld]);
      setValidation(null);
    } else if (drawMode === 'road') {
      setRoadPoly((prev) => [...prev, [u, v]]);
    } else {
      setCrosswalkPoly((prev) => [...prev, [u, v]]);
    }
  };

  const handleValidate = async () => {
    try {
      setError(null);
      const res = await api.validateCalibration(imagePoints, worldPoints);
      setValidation(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Validation request failed');
    }
  };

  const handleSave = async () => {
    try {
      setSaving(true);
      setError(null);
      const created = await api.createCalibration({
        name: profileName,
        video_id: selectedVideoId || undefined,
        image_points: imagePoints,
        world_points: worldPoints,
        road_regions: roadPoly.length >= 3 ? [{ name: 'Road Carriageway', polygon_px: roadPoly }] : [],
        conflict_zones:
          crosswalkPoly.length >= 3
            ? [{ name: 'Pedestrian Crossing Zone', zone_type: 'pedestrian_crossing', polygon_px: crosswalkPoly }]
            : [],
      });
      setPreviewUrl(created.preview_url);
      setValidation({
        is_valid: created.is_valid,
        reprojection_error_m: created.reprojection_error_m,
        reprojection_error_px: created.reprojection_error_px,
        condition_number: created.condition_number,
        validation_message: created.validation_message,
      });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save calibration profile');
    } finally {
      setSaving(false);
    }
  };

  const loadPresetPoints = () => {
    setImagePoints([
      [160, 660],
      [1120, 660],
      [930, 260],
      [350, 260],
    ]);
    setWorldPoints([
      [0, 0],
      [24, 0],
      [24, 14],
      [0, 14],
    ]);
    setCrosswalkPoly([
      [587, 560],
      [693, 560],
      [670, 306],
      [610, 306],
    ]);
    setValidation(null);
  };

  const handleLoadProfile = async (p: CalibrationProfileItem) => {
    setProfileName(p.name);
    setImagePoints(p.image_points);
    setWorldPoints(p.world_points);
    setRoadPoly(p.road_regions?.[0]?.polygon_px || []);
    setCrosswalkPoly(p.conflict_zones?.[0]?.polygon_px || []);
    setValidation({
      is_valid: p.is_valid,
      reprojection_error_m: p.reprojection_error_m,
      reprojection_error_px: p.reprojection_error_px,
      condition_number: p.condition_number,
      validation_message: p.validation_message,
    });
    if (p.preview_url) {
      setPreviewUrl(p.preview_url);
    } else if (selectedVideoId) {
      try {
        const prev = await api.renderCalibrationPreview(p.id, selectedVideoId);
        setPreviewUrl(prev.preview_url);
      } catch {
        // ignore if video unavailable
      }
    }
  };

  return (
    <div className="space-y-6">
      {error && (
        <div className="panel-card p-4 bg-red-50 border-red-200 text-red-800 text-sm">{error}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Interactive Canvas */}
        <div className="lg:col-span-8 space-y-4">
          <div className="panel-card p-4">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
              <div className="flex items-center gap-2">
                <select
                  value={selectedVideoId}
                  onChange={(e) => setSelectedVideoId(e.target.value)}
                  className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm bg-white"
                >
                  {videos.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.original_name} ({v.width}x{v.height})
                    </option>
                  ))}
                </select>
                <button
                  onClick={loadPresetPoints}
                  className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium hover:bg-slate-50"
                >
                  Load Synthetic Example Points
                </button>
              </div>
              <div className="flex items-center gap-1.5 bg-slate-100 p-1 rounded-lg text-xs">
                {(['points', 'road', 'crosswalk'] as DrawMode[]).map((mode) => (
                  <button
                    key={mode}
                    onClick={() => setDrawMode(mode)}
                    className={`px-2.5 py-1 rounded-md font-medium capitalize ${
                      drawMode === mode ? 'bg-[#0B1739] text-white' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {mode === 'points' ? '1. Ground Points' : mode === 'road' ? '2. Road Region' : '3. Crossing Zone'}
                  </button>
                ))}
              </div>
            </div>

            <div className="relative rounded-lg overflow-hidden border border-slate-200 bg-slate-900 aspect-video">
              {activeVideo?.thumbnail_url ? (
                <img
                  src={activeVideo.thumbnail_url}
                  alt={activeVideo.original_name}
                  className="w-full h-full object-fill select-none"
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-slate-400 text-sm">
                  Upload or seed a video first to calibrate on a camera frame.
                </div>
              )}
              <svg
                viewBox={`0 0 ${imgW} ${imgH}`}
                preserveAspectRatio="none"
                onClick={handleSvgClick}
                className="absolute inset-0 w-full h-full cursor-crosshair"
              >
                {roadPoly.length >= 2 && (
                  <polygon
                    points={roadPoly.map((p) => `${p[0]},${p[1]}`).join(' ')}
                    fill="rgba(37,99,235,0.18)"
                    stroke="#2563EB"
                    strokeWidth={3}
                  />
                )}
                {crosswalkPoly.length >= 2 && (
                  <polygon
                    points={crosswalkPoly.map((p) => `${p[0]},${p[1]}`).join(' ')}
                    fill="rgba(217,119,6,0.22)"
                    stroke="#D97706"
                    strokeWidth={3}
                  />
                )}
                {imagePoints.length >= 3 && (
                  <polygon
                    points={imagePoints.map((p) => `${p[0]},${p[1]}`).join(' ')}
                    fill="rgba(13,148,136,0.12)"
                    stroke="#0D9488"
                    strokeWidth={2}
                    strokeDasharray="8 6"
                  />
                )}
                {imagePoints.map((pt, idx) => (
                  <g key={idx}>
                    <circle cx={pt[0]} cy={pt[1]} r={9} fill="#2563EB" stroke="#FFFFFF" strokeWidth={2.5} />
                    <text x={pt[0] + 12} y={pt[1] - 8} fill="#FFFFFF" fontSize={22} fontWeight="bold">
                      P{idx + 1}
                    </text>
                  </g>
                ))}
              </svg>
            </div>
            <p className="text-xs text-slate-500 mt-2">
              Click 4+ non-collinear ground-plane landmarks in consistent clockwise/counter-clockwise order, enter real-world metres on the right, then validate and save.
            </p>
          </div>

          {previewUrl && (
            <div className="panel-card p-4">
              <h4 className="text-sm font-semibold text-slate-900 mb-2 flex items-center gap-2">
                <Compass className="w-4 h-4 text-teal-600" />
                Projected Ground Plane &amp; Top-Down Bird&apos;s-Eye View
              </h4>
              <img src={previewUrl} alt="Calibration Preview" className="w-full rounded-lg border border-slate-200" />
            </div>
          )}
        </div>

        {/* Right: Coordinates, Validation & Saved Profiles */}
        <div className="lg:col-span-4 space-y-4">
          <div className="panel-card p-4 space-y-4">
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Crosshair className="w-4 h-4 text-blue-600" />
              Real-World Coordinates (Metres)
            </h3>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Profile Name</label>
              <input
                type="text"
                value={profileName}
                onChange={(e) => setProfileName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
              />
            </div>

            <div className="space-y-2 max-h-56 overflow-y-auto">
              {imagePoints.length === 0 ? (
                <div className="text-xs text-slate-400 py-4 text-center">
                  Click on the camera frame to place Point 1..4.
                </div>
              ) : (
                imagePoints.map((pt, idx) => (
                  <div key={idx} className="grid grid-cols-12 gap-1.5 items-center text-xs">
                    <span className="col-span-2 font-semibold text-slate-700">P{idx + 1}</span>
                    <span className="col-span-4 font-mono text-slate-500">
                      ({pt[0].toFixed(0)}, {pt[1].toFixed(0)})
                    </span>
                    <input
                      type="number"
                      step="0.5"
                      value={worldPoints[idx]?.[0] ?? 0}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value) || 0;
                        setWorldPoints((prev) => prev.map((w, i) => (i === idx ? [val, w[1]] : w)));
                      }}
                      className="col-span-3 border border-slate-300 rounded px-1.5 py-1 font-mono"
                      aria-label={`P${idx + 1} X metres`}
                    />
                    <input
                      type="number"
                      step="0.5"
                      value={worldPoints[idx]?.[1] ?? 0}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value) || 0;
                        setWorldPoints((prev) => prev.map((w, i) => (i === idx ? [w[0], val] : w)));
                      }}
                      className="col-span-3 border border-slate-300 rounded px-1.5 py-1 font-mono"
                      aria-label={`P${idx + 1} Y metres`}
                    />
                  </div>
                ))
              )}
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => {
                  setImagePoints([]);
                  setWorldPoints([]);
                  setRoadPoly([]);
                  setCrosswalkPoly([]);
                  setValidation(null);
                }}
                className="px-2.5 py-1.5 rounded-lg border border-slate-300 text-xs inline-flex items-center gap-1 hover:bg-slate-50"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
              <button
                onClick={() => void handleValidate()}
                className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-900 text-white text-xs font-medium"
              >
                Validate Geometry
              </button>
              <button
                onClick={() => void handleSave()}
                disabled={saving || imagePoints.length < 4}
                className="flex-1 px-3 py-1.5 rounded-lg bg-[#0D9488] hover:bg-teal-700 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
              >
                <Save className="w-3.5 h-3.5" />
                {saving ? 'Saving...' : 'Save Profile'}
              </button>
            </div>

            {validation && (
              <div
                className={`p-3 rounded-lg border text-xs ${
                  validation.is_valid
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                    : 'bg-red-50 border-red-200 text-red-900'
                }`}
              >
                <div className="font-semibold flex items-center gap-1.5">
                  {validation.is_valid ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  ) : (
                    <XCircle className="w-4 h-4 text-red-600" />
                  )}
                  {validation.is_valid ? 'Valid Calibration' : 'Degenerate Geometry Rejected'}
                </div>
                <p className="mt-1">{validation.validation_message}</p>
                {validation.is_valid && (
                  <p className="mt-1 font-mono text-[11px]">
                    Cond: {validation.condition_number} · Reproj: {validation.reprojection_error_m}m /{' '}
                    {validation.reprojection_error_px}px
                  </p>
                )}
              </div>
            )}
          </div>

          {/* Saved Calibration Profiles */}
          <div className="panel-card p-4">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">
              Saved Calibration Profiles ({profiles.length})
            </h4>
            <div className="space-y-2 max-h-64 overflow-y-auto">
              {profiles.map((p) => (
                <div key={p.id} className="p-2.5 rounded-lg border border-slate-200 text-xs flex items-start justify-between gap-2">
                  <button onClick={() => void handleLoadProfile(p)} className="text-left flex-1">
                    <div className="font-semibold text-slate-800 hover:text-blue-600">{p.name}</div>
                    <div className="text-[11px] text-slate-500">
                      {p.image_points.length} pts · {p.conflict_zones.length} zone(s) · RMS {p.reprojection_error_m ?? '—'}m
                    </div>
                  </button>
                  <button
                    onClick={() => void api.deleteCalibration(p.id).then(loadAll)}
                    className="p-1 text-slate-400 hover:text-red-600"
                    title="Delete calibration"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
