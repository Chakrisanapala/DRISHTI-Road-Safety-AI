import React, { useEffect, useState } from 'react';
import { Cpu, Save, ShieldCheck, Trash2 } from 'lucide-react';
import { api } from '../services/api';
import type { JobItem, VideoItem } from '../types/drishti';

export const SettingsPage: React.FC = () => {
  const [settings, setSettings] = useState<Record<string, any>>({});
  const [diagnostics, setDiagnostics] = useState<Record<string, any>>({});
  const [jobs, setJobs] = useState<JobItem[]>([]);
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    const [st, diag, jobList, vidList] = await Promise.all([
      api.getSettings(),
      api.getDiagnostics(),
      api.listJobs('all'),
      api.listVideos('all'),
    ]);
    setSettings(st);
    setDiagnostics(diag);
    setJobs(jobList);
    setVideos(vidList);
  };

  useEffect(() => {
    void loadAll().catch((e) => setError(e instanceof Error ? e.message : 'Failed to load settings'));
  }, []);

  const handleSave = async () => {
    try {
      setError(null);
      const updated = await api.updateSettings({
        confidence_threshold: Number(settings.confidence_threshold),
        sample_fps: Number(settings.sample_fps),
        inference_width: Number(settings.inference_width),
        use_onnx: Boolean(settings.use_onnx),
        data_retention_days: Number(settings.data_retention_days),
        critical_ttc_sec: Number(settings.critical_ttc_sec),
        high_ttc_sec: Number(settings.high_ttc_sec),
        moderate_ttc_sec: Number(settings.moderate_ttc_sec),
        low_ttc_sec: Number(settings.low_ttc_sec),
        critical_pet_sec: Number(settings.critical_pet_sec),
        high_pet_sec: Number(settings.high_pet_sec),
        moderate_pet_sec: Number(settings.moderate_pet_sec),
        low_pet_sec: Number(settings.low_pet_sec),
      });
      setSettings(updated);
      setSavedMsg('Settings saved to SQLite configuration store.');
      setTimeout(() => setSavedMsg(null), 3000);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save settings');
    }
  };

  return (
    <div className="space-y-6">
      {error && <div className="panel-card p-3 bg-red-50 border-red-200 text-red-800 text-xs">{error}</div>}
      {savedMsg && <div className="panel-card p-3 bg-emerald-50 border-emerald-200 text-emerald-800 text-xs">{savedMsg}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 panel-card p-5 space-y-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Model Preferences &amp; Provisional Risk Thresholds
            </h3>
            <button
              onClick={() => void handleSave()}
              className="px-3.5 py-1.5 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold inline-flex items-center gap-1.5"
            >
              <Save className="w-3.5 h-3.5" /> Save Settings
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 text-xs">
            <div>
              <label className="block font-medium text-slate-600 mb-1">Default Confidence</label>
              <input
                type="number"
                step="0.05"
                value={settings.confidence_threshold ?? 0.35}
                onChange={(e) => setSettings({ ...settings, confidence_threshold: parseFloat(e.target.value) })}
                className="w-full rounded border border-slate-300 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block font-medium text-slate-600 mb-1">Default Sample FPS</label>
              <input
                type="number"
                step="1"
                value={settings.sample_fps ?? 5}
                onChange={(e) => setSettings({ ...settings, sample_fps: parseFloat(e.target.value) })}
                className="w-full rounded border border-slate-300 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block font-medium text-slate-600 mb-1">Retention (Days)</label>
              <input
                type="number"
                value={settings.data_retention_days ?? 30}
                onChange={(e) => setSettings({ ...settings, data_retention_days: parseInt(e.target.value, 10) })}
                className="w-full rounded border border-slate-300 px-2.5 py-1.5"
              />
            </div>
          </div>

          <div>
            <div className="text-xs font-semibold text-slate-700 mb-2">
              Provisional Configurable TTC &amp; PET Thresholds (seconds — surrogate conflict tiers only)
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              {[
                ['critical_ttc_sec', 'Critical TTC'],
                ['high_ttc_sec', 'High TTC'],
                ['moderate_ttc_sec', 'Moderate TTC'],
                ['low_ttc_sec', 'Low TTC'],
                ['critical_pet_sec', 'Critical PET'],
                ['high_pet_sec', 'High PET'],
                ['moderate_pet_sec', 'Moderate PET'],
                ['low_pet_sec', 'Low PET'],
              ].map(([key, label]) => (
                <div key={key}>
                  <label className="block text-slate-500 mb-1">{label}</label>
                  <input
                    type="number"
                    step="0.1"
                    value={settings[key] ?? ''}
                    onChange={(e) => setSettings({ ...settings, [key]: parseFloat(e.target.value) })}
                    className="w-full rounded border border-slate-300 px-2 py-1 font-mono"
                  />
                </div>
              ))}
            </div>
          </div>

          <div className="flex items-center justify-between pt-2 border-t border-slate-100">
            <label className="flex items-center gap-2 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={Boolean(settings.use_onnx)}
                onChange={(e) => setSettings({ ...settings, use_onnx: e.target.checked })}
              />
              Prefer ONNX Runtime CPU Acceleration by default
            </label>
            <button
              onClick={() => void api.cleanupRetention().then(() => loadAll())}
              className="px-3 py-1.5 rounded border border-slate-300 text-xs hover:bg-slate-50"
            >
              Run Retention Cleanup
            </button>
          </div>
        </div>

        {/* System Diagnostics */}
        <div className="lg:col-span-5 panel-card p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <Cpu className="w-4 h-4 text-teal-600" />
            System Diagnostics &amp; Software Versions
          </h3>
          <dl className="space-y-2 text-xs">
            {[
              ['App Version', `${diagnostics.app_name || 'DRISHTI'} v${diagnostics.app_version || '1.0.0'}`],
              ['Python / Platform', `${diagnostics.python_version || '—'} · ${diagnostics.cpu_count_logical || '—'} logical CPUs`],
              ['Memory (RAM / Process RSS)', `${diagnostics.ram_available_gb || '—'} / ${diagnostics.ram_total_gb || '—'} GB free · ${diagnostics.process_rss_mb || '—'} MB RSS`],
              ['PyTorch / OpenCV / Ultralytics', `${diagnostics.torch_version || '—'} / ${diagnostics.opencv_version || '—'} / ${diagnostics.ultralytics_version || '—'}`],
              ['YOLO11n Weights (.pt / .onnx)', `${diagnostics.yolo11n_pt_available ? 'Ready' : 'Auto-fetch on first run'} · ONNX: ${diagnostics.yolo11n_onnx_available ? 'Exported' : 'On demand'}`],
              ['SQLite Store', `${diagnostics.database_size_kb || 0} KB (${diagnostics.video_count || 0} videos, ${diagnostics.event_count || 0} events)`],
            ].map(([k, v]) => (
              <div key={k} className="flex justify-between gap-3 border-b border-slate-100 pb-1.5">
                <dt className="text-slate-500">{k}</dt>
                <dd className="font-mono text-slate-800 text-right">{v}</dd>
              </div>
            ))}
          </dl>
          <div className="p-3 rounded-lg bg-teal-50 border border-teal-200 text-xs text-teal-900 space-y-1">
            <div className="font-semibold flex items-center gap-1.5">
              <ShieldCheck className="w-4 h-4 text-teal-700" /> Privacy &amp; Ethics Safeguards
            </div>
            {(diagnostics.privacy_guarantees as string[] | undefined)?.map((g, i) => (
              <div key={i}>• {g}</div>
            ))}
          </div>
        </div>
      </div>

      {/* Analysis & Video Deletion Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="panel-card p-5">
          <h4 className="text-sm font-semibold text-slate-900 mb-3">Analysis Jobs ({jobs.length})</h4>
          <div className="space-y-2 max-h-64 overflow-y-auto text-xs">
            {jobs.map((j) => (
              <div key={j.id} className="p-2.5 rounded-lg border border-slate-200 flex items-center justify-between">
                <div>
                  <div className="font-medium text-slate-800">{j.video_name || j.video_id}</div>
                  <div className="text-slate-500 font-mono">
                    {j.id} · {j.status} · {j.near_miss_count} events
                  </div>
                </div>
                <button
                  onClick={() => void api.deleteJob(j.id).then(loadAll)}
                  className="p-1.5 text-slate-400 hover:text-red-600"
                  title="Delete analysis job"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="panel-card p-5">
          <h4 className="text-sm font-semibold text-slate-900 mb-3">Stored Videos ({videos.length})</h4>
          <div className="space-y-2 max-h-64 overflow-y-auto text-xs">
            {videos.map((v) => (
              <div key={v.id} className="p-2.5 rounded-lg border border-slate-200 flex items-center justify-between">
                <div>
                  <div className="font-medium text-slate-800">{v.original_name}</div>
                  <div className="text-slate-500 font-mono">
                    {v.source_type} · {v.width}x{v.height} · {v.duration_sec}s
                  </div>
                </div>
                <button
                  onClick={() => void api.deleteVideo(v.id).then(loadAll)}
                  className="p-1.5 text-slate-400 hover:text-red-600"
                  title="Delete video"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
