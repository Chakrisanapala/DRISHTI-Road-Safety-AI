import React, { useEffect, useState } from 'react';
import { Download, Flame, Layers } from 'lucide-react';
import { api } from '../services/api';
import type { JobItem, SourceFilter } from '../types/drishti';

interface Props {
  sourceFilter: SourceFilter;
  initialJobId?: string;
}

type LayerMode = 'density_img' | 'conflict_grid' | 'exposure_grid' | 'normalized_rate';

export const RiskHeatmapPage: React.FC<Props> = ({ sourceFilter, initialJobId }) => {
  const [jobs, setJobs] = useState<JobItem[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>(initialJobId || '');
  const [severity, setSeverity] = useState<string>('all');
  const [layer, setLayer] = useState<LayerMode>('density_img');
  const [heatmap, setHeatmap] = useState<Awaited<ReturnType<typeof api.getHeatmap>> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .listJobs(sourceFilter)
      .then((list) => {
        const done = list.filter((j) => j.status === 'completed');
        setJobs(done);
        if (initialJobId && done.some((j) => j.id === initialJobId)) {
          setSelectedJobId(initialJobId);
        } else if (done.length > 0 && !done.some((j) => j.id === selectedJobId)) {
          setSelectedJobId(done[0].id);
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load jobs'));
  }, [sourceFilter, initialJobId]);

  useEffect(() => {
    if (!selectedJobId) {
      setHeatmap(null);
      return;
    }
    void api
      .getHeatmap(selectedJobId, severity)
      .then(setHeatmap)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load spatial heatmap'));
  }, [selectedJobId, severity]);

  const activeGrid: number[][] =
    !heatmap
      ? []
      : layer === 'conflict_grid'
      ? heatmap.conflict_weight_grid
      : layer === 'exposure_grid'
      ? heatmap.exposure_grid
      : heatmap.normalized_rate_grid;

  const flatMax = activeGrid.length > 0 ? Math.max(1e-6, ...activeGrid.flat()) : 1;

  return (
    <div className="space-y-6">
      {error && <div className="panel-card p-3 bg-red-50 border-red-200 text-red-800 text-xs">{error}</div>}

      <div className="panel-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <select
            value={selectedJobId}
            onChange={(e) => setSelectedJobId(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm bg-white"
          >
            <option value="">Select completed analysis...</option>
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.video_name || j.video_id} ({j.near_miss_count} events)
              </option>
            ))}
          </select>

          <select
            value={severity}
            onChange={(e) => setSeverity(e.target.value)}
            className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm bg-white"
          >
            <option value="all">All Severities</option>
            <option value="Critical">Critical Only</option>
            <option value="High">High Only</option>
            <option value="Moderate">Moderate Only</option>
            <option value="Low">Low Only</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 bg-slate-100 p-1 rounded-lg text-xs">
          {[
            { id: 'density_img', label: 'Gaussian Density' },
            { id: 'conflict_grid', label: 'Conflict Severity Grid' },
            { id: 'exposure_grid', label: 'Traffic Exposure Volume' },
            { id: 'normalized_rate', label: 'Exposure-Normalized Rate' },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setLayer(tab.id as LayerMode)}
              className={`px-2.5 py-1 rounded-md font-medium ${
                layer === tab.id ? 'bg-[#0B1739] text-white' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {heatmap ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-8 panel-card p-5 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                  <Flame className="w-4 h-4 text-red-600" />
                  {heatmap.video_name}
                </h3>
                <p className="text-xs text-slate-500">
                  Calibration Status:{' '}
                  <strong className={heatmap.is_calibrated ? 'text-teal-700' : 'text-amber-700'}>
                    {heatmap.is_calibrated ? 'Calibrated Metric Plane' : 'Uncalibrated Image Coordinates'}
                  </strong>{' '}
                  · Rate normalized where cell exposure ≥ {heatmap.min_exposure_for_rate} tracked observations.
                </p>
              </div>
              {heatmap.heatmap_overlay_url && (
                <a
                  href={heatmap.heatmap_overlay_url}
                  download={`${heatmap.job_id}_heatmap.png`}
                  className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium hover:bg-slate-50 inline-flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5 text-teal-600" />
                  Export Heatmap PNG
                </a>
              )}
            </div>

            {layer === 'density_img' && heatmap.heatmap_overlay_url ? (
              <img
                src={heatmap.heatmap_overlay_url}
                alt="Spatial Risk Heatmap"
                className="w-full rounded-lg border border-slate-200"
              />
            ) : (
              <div className="relative rounded-lg overflow-hidden border border-slate-200 bg-slate-900 aspect-video">
                {heatmap.background_url && (
                  <img
                    src={heatmap.background_url}
                    alt="Reference Frame"
                    className="w-full h-full object-fill opacity-85"
                  />
                )}
                <div
                  className="absolute inset-0 grid"
                  style={{
                    gridTemplateColumns: `repeat(${heatmap.grid_cols}, minmax(0, 1fr))`,
                    gridTemplateRows: `repeat(${heatmap.grid_rows}, minmax(0, 1fr))`,
                  }}
                >
                  {activeGrid.map((row, rIdx) =>
                    row.map((val, cIdx) => {
                      const norm = val > 0 ? Math.min(1, val / flatMax) : 0;
                      const bg =
                        layer === 'exposure_grid'
                          ? `rgba(37, 99, 235, ${norm * 0.65})`
                          : layer === 'normalized_rate'
                          ? `rgba(217, 119, 6, ${norm * 0.72})`
                          : `rgba(220, 38, 38, ${norm * 0.72})`;
                      return (
                        <div
                          key={`${rIdx}-${cIdx}`}
                          style={{ backgroundColor: val > 0 ? bg : 'transparent' }}
                          title={`Cell (${rIdx},${cIdx}): ${val}`}
                          className="border border-white/5"
                        />
                      );
                    })
                  )}
                </div>
              </div>
            )}

            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-600 flex items-center gap-2">
              <Layers className="w-4 h-4 text-blue-600 shrink-0" />
              <span>
                <strong>High Volume vs. High Risk:</strong> Traffic Exposure Volume highlights where road users pass most frequently; Exposure-Normalized Rate highlights locations with elevated conflicts per 100 observations.
              </span>
            </div>
          </div>

          <div className="lg:col-span-4 space-y-4">
            <div className="panel-card p-4">
              <h4 className="text-sm font-semibold text-slate-900 mb-3">Zone-Wise Conflict Counts</h4>
              {heatmap.zone_stats.length === 0 ? (
                <p className="text-xs text-slate-400 py-4">No custom conflict zones defined on this calibration.</p>
              ) : (
                <div className="space-y-2.5">
                  {heatmap.zone_stats.map((z) => (
                    <div key={z.zone_id} className="p-3 rounded-lg border border-slate-200 text-xs">
                      <div className="font-semibold text-slate-900">{z.zone_name}</div>
                      <div className="grid grid-cols-2 gap-1 mt-1.5 text-slate-600">
                        <span>Conflicts: <strong>{z.total_conflicts}</strong></span>
                        <span>Critical: <strong className="text-red-700">{z.critical_count}</strong></span>
                        <span>Exposure obs: <strong>{z.exposure_observations}</strong></span>
                        <span>
                          Rate/100:{' '}
                          <strong>
                            {z.conflicts_per_100_observations !== null ? z.conflicts_per_100_observations : 'Insufficient'}
                          </strong>
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="panel-card p-4">
              <h4 className="text-sm font-semibold text-slate-900 mb-3">Top Hotspot Grid Cells</h4>
              {heatmap.top_hotspots.length === 0 ? (
                <p className="text-xs text-slate-400 py-4">No spatial hotspots found for current filter.</p>
              ) : (
                <div className="space-y-2 text-xs">
                  {heatmap.top_hotspots.map((h, i) => (
                    <div key={i} className="p-2.5 rounded-lg bg-slate-50 border border-slate-200 flex justify-between">
                      <div>
                        <span className="font-semibold text-slate-800">Cell ({h.col}, {h.row})</span>
                        <div className="text-[11px] text-slate-500">
                          {h.conflict_count} conflict(s) · {h.exposure_observations} pass-through obs
                        </div>
                      </div>
                      <div className="text-right font-mono">
                        <div className="text-red-700 font-semibold">Wt {h.severity_weight}</div>
                        <div className="text-[11px] text-slate-500">
                          {h.exposure_normalized_rate !== null ? `${h.exposure_normalized_rate}/100` : 'Low exp.'}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="panel-card p-12 text-center text-sm text-slate-400">
          Select a completed video analysis job to inspect spatial conflict density and exposure-normalized risk.
        </div>
      )}
    </div>
  );
};
