import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  FileVideo,
  FlaskConical,
  Footprints,
  ShieldAlert,
  Users,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type { DashboardOverview, SourceFilter } from '../types/drishti';
import { RiskBadge, SourceBadge } from '../components/Badges';

interface Props {
  sourceFilter: SourceFilter;
  onNavigate: (page: string, context?: { eventId?: string; jobId?: string }) => void;
}

const RISK_COLORS: Record<string, string> = {
  Critical: '#DC2626',
  High: '#EA580C',
  Moderate: '#D97706',
  Low: '#2563EB',
  'Insufficient evidence': '#64748B',
};

export const OverviewPage: React.FC<Props> = ({ sourceFilter, onNavigate }) => {
  const [data, setData] = useState<DashboardOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [seeding, setSeeding] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    try {
      setLoading(true);
      setError(null);
      const res = await api.getOverview(sourceFilter);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dashboard overview');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [sourceFilter]);

  const handleSeedDemo = async () => {
    try {
      setSeeding(true);
      setError(null);
      await api.generateSyntheticSuite(true);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to generate synthetic demonstration suite');
    } finally {
      setSeeding(false);
    }
  };

  if (loading && !data) {
    return (
      <div className="panel-card p-8 text-center text-slate-500">
        Loading real-time database metrics...
      </div>
    );
  }

  if (error) {
    return (
      <div className="panel-card p-6 border-red-200 bg-red-50 text-red-800 flex items-center justify-between">
        <span>{error}</span>
        <button onClick={() => void load()} className="px-3 py-1.5 bg-red-700 text-white rounded-lg text-sm">
          Retry
        </button>
      </div>
    );
  }

  if (!data) return null;

  const kpis = data.kpis;
  const kpiCards = [
    { label: 'Videos Analysed', value: kpis.total_videos_analysed, sub: `${kpis.total_uploaded_videos} stored`, icon: FileVideo, accent: 'text-blue-600 bg-blue-50' },
    { label: 'Road Users Tracked', value: kpis.total_road_users_tracked, sub: 'Confirmed multi-frame tracks', icon: Users, accent: 'text-teal-700 bg-teal-50' },
    { label: 'Pedestrians Identified', value: kpis.pedestrians_identified, sub: 'Rider-disambiguated', icon: Footprints, accent: 'text-blue-700 bg-blue-50' },
    { label: 'Two-Wheelers Identified', value: kpis.two_wheelers_identified, sub: 'Motorcycles & bicycles', icon: Activity, accent: 'text-teal-700 bg-teal-50' },
    { label: 'Potential Near-Misses', value: kpis.potential_near_miss_events, sub: `${kpis.eligible_interactions} eligible interactions`, icon: AlertTriangle, accent: 'text-amber-700 bg-amber-50' },
    { label: 'Critical Interactions', value: kpis.critical_interactions, sub: 'TTC<=1.0s / PET<=0.8s / Sim.', icon: ShieldAlert, accent: 'text-red-700 bg-red-50' },
    { label: 'Near-Misses / 100 Eligible', value: kpis.near_misses_per_100_eligible, sub: 'Exposure-indexed rate', icon: BarChart3, accent: 'text-navy-900 bg-slate-100' },
  ];

  return (
    <div className="space-y-6">
      {/* Provenance & Quick Action Bar */}
      <div className="panel-card p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3 text-sm text-slate-600">
          <Database className="w-4 h-4 text-teal-600" />
          <span>
            Completed jobs in SQLite: <strong className="text-slate-900">{data.provenance_counts.real_completed_jobs}</strong> Real Footage ·{' '}
            <strong className="text-indigo-700">{data.provenance_counts.synthetic_completed_jobs}</strong> Synthetic Demo
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => onNavigate('video')}
            className="px-3.5 py-2 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-sm font-medium transition"
          >
            Analyse New Video
          </button>
          <button
            onClick={() => void handleSeedDemo()}
            disabled={seeding}
            className="px-3.5 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-sm font-medium inline-flex items-center gap-1.5 disabled:opacity-50"
          >
            <FlaskConical className="w-4 h-4 text-teal-600" />
            {seeding ? 'Generating 10 Scenarios...' : 'Run 10 Synthetic Benchmark Scenarios'}
          </button>
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7 gap-4">
        {kpiCards.map((card) => {
          const Icon = card.icon;
          return (
            <div key={card.label} className="panel-card p-4 flex flex-col justify-between">
              <div className="flex items-start justify-between gap-2">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wide">{card.label}</span>
                <div className={`p-2 rounded-lg ${card.accent}`}>
                  <Icon className="w-4 h-4" />
                </div>
              </div>
              <div className="mt-3">
                <div className="text-2xl font-bold text-slate-900">{card.value}</div>
                <div className="text-[11px] text-slate-500 mt-0.5">{card.sub}</div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Charts + Data Quality */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="panel-card p-5">
          <h3 className="text-sm font-semibold text-slate-900">Risk Severity Distribution</h3>
          <p className="text-xs text-slate-500 mb-4">Provisional surrogate conflict tiers from completed runs</p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.risk_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="level" tick={{ fontSize: 11 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {data.risk_distribution.map((entry) => (
                    <Cell key={entry.level} fill={RISK_COLORS[entry.level] || '#2563EB'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card p-5">
          <h3 className="text-sm font-semibold text-slate-900">Near-Miss Event Timeline</h3>
          <p className="text-xs text-slate-500 mb-4">Detected interactions grouped by timestamp window</p>
          {data.event_timeline.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-sm text-slate-400">
              No timestamped near-miss events recorded for current filter.
            </div>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.event_timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="total" name="All Events" fill="#0D9488" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="critical" name="Critical" fill="#DC2626" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="panel-card p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Cpu className="w-4 h-4 text-teal-600" />
              Data Quality &amp; Calibration Indicators
            </h3>
            <p className="text-xs text-slate-500 mb-4">Audit metrics governing surrogate metric validity</p>
            <dl className="space-y-3 text-sm">
              <div className="flex justify-between border-b border-slate-100 pb-2">
                <dt className="text-slate-600">Calibrated Analysis Runs</dt>
                <dd className="font-semibold text-slate-900">
                  {data.data_quality.calibrated_jobs} / {data.data_quality.calibrated_jobs + data.data_quality.uncalibrated_jobs}
                </dd>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-2">
                <dt className="text-slate-600">Mean Detection Confidence</dt>
                <dd className="font-semibold text-slate-900">
                  {data.data_quality.mean_confidence !== null ? data.data_quality.mean_confidence : '—'}
                </dd>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-2">
                <dt className="text-slate-600">Occlusion Prediction Ratio</dt>
                <dd className="font-semibold text-slate-900">
                  {data.data_quality.mean_occlusion_prediction_ratio !== null
                    ? `${(data.data_quality.mean_occlusion_prediction_ratio * 100).toFixed(1)}%`
                    : '—'}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-600">Ambiguous Rider Tracks</dt>
                <dd className="font-semibold text-amber-700">{data.data_quality.ambiguous_rider_tracks}</dd>
              </div>
            </dl>
          </div>
          <div className="mt-4 p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-600">
            <CheckCircle2 className="w-3.5 h-3.5 inline text-teal-600 mr-1" />
            Provisional thresholds indicate surrogate conflict severity only — never calibrated crash probability.
          </div>
        </div>
      </div>

      {/* Recent Events & Processing History */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="panel-card p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Recent Near-Miss Detections</h3>
            <button
              onClick={() => onNavigate('events')}
              className="text-xs font-medium text-blue-600 hover:underline"
            >
              Open Explorer
            </button>
          </div>
          {data.recent_events.length === 0 ? (
            <div className="py-10 text-center text-sm text-slate-400">
              No events yet. Upload a traffic video or generate the 10-scenario synthetic suite.
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {data.recent_events.map((ev) => (
                <button
                  key={ev.id}
                  onClick={() => onNavigate('events', { eventId: ev.id })}
                  className="w-full text-left py-3 hover:bg-slate-50 px-2 rounded-lg transition flex items-start justify-between gap-3"
                >
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <RiskBadge level={ev.risk_level} />
                      <SourceBadge sourceType={ev.source_type} />
                      <span className="text-xs font-mono text-slate-500">@{ev.peak_timestamp_sec.toFixed(2)}s</span>
                    </div>
                    <p className="text-xs text-slate-700 mt-1.5 line-clamp-2">{ev.explanation_text}</p>
                  </div>
                  <div className="text-right text-xs font-mono text-slate-600 shrink-0">
                    <div>TTC: {ev.min_ttc_sec !== null ? `${ev.min_ttc_sec.toFixed(2)}s` : '—'}</div>
                    <div>PET: {ev.simultaneous_occupancy ? '0.00s' : ev.pet_sec !== null ? `${ev.pet_sec.toFixed(2)}s` : '—'}</div>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="panel-card p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Recent Processing History</h3>
            <button
              onClick={() => onNavigate('video')}
              className="text-xs font-medium text-blue-600 hover:underline"
            >
              Video Analysis
            </button>
          </div>
          {data.processing_history.length === 0 ? (
            <div className="py-10 text-center text-sm text-slate-400">
              No analysis jobs executed yet.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-2">Video</th>
                    <th className="py-2 pr-2">Source</th>
                    <th className="py-2 pr-2">Calibrated</th>
                    <th className="py-2 pr-2">Tracks</th>
                    <th className="py-2 pr-2">Events</th>
                    <th className="py-2">Speed / RAM</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.processing_history.map((job) => (
                    <tr key={job.id} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-2 font-medium text-slate-800 max-w-[160px] truncate">
                        {job.video_name || job.video_id}
                      </td>
                      <td className="py-2.5 pr-2">
                        <SourceBadge sourceType={job.source_type} />
                      </td>
                      <td className="py-2.5 pr-2">
                        {job.is_calibrated_run ? (
                          <span className="text-teal-700 font-medium">Yes</span>
                        ) : (
                          <span className="text-amber-700 font-medium">Uncalibrated</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-2 font-mono">{job.total_tracks}</td>
                      <td className="py-2.5 pr-2 font-mono">
                        {job.near_miss_count} ({job.critical_count} crit)
                      </td>
                      <td className="py-2.5 font-mono text-slate-600">
                        {job.effective_fps ? `${job.effective_fps} fps` : '—'} ·{' '}
                        {job.peak_memory_mb ? `${job.peak_memory_mb.toFixed(0)} MB` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
