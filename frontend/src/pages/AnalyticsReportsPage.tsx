import React, { useEffect, useState } from 'react';
import { Download, FileSpreadsheet, FileText } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type { SourceFilter } from '../types/drishti';

interface Props {
  sourceFilter: SourceFilter;
}

export const AnalyticsReportsPage: React.FC<Props> = ({ sourceFilter }) => {
  const [summary, setSummary] = useState<Awaited<ReturnType<typeof api.getAnalyticsSummary>> | null>(null);
  const [reports, setReports] = useState<Awaited<ReturnType<typeof api.listReports>>>([]);
  const [reportTitle, setReportTitle] = useState('DRISHTI Road Safety Near-Miss Assessment Report');
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    const [sum, reps] = await Promise.all([api.getAnalyticsSummary(sourceFilter), api.listReports()]);
    setSummary(sum);
    setReports(reps);
  };

  useEffect(() => {
    void loadAll().catch((e) => setError(e instanceof Error ? e.message : 'Failed to load analytics'));
  }, [sourceFilter]);

  const handleGenerate = async (format: 'pdf' | 'csv') => {
    try {
      setGenerating(true);
      setError(null);
      await api.generateReport({ source_filter: sourceFilter, title: reportTitle, format });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Report generation failed');
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-6">
      {error && <div className="panel-card p-3 bg-red-50 border-red-200 text-red-800 text-xs">{error}</div>}

      {/* Report Export Header */}
      <div className="panel-card p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex-1 min-w-[240px]">
          <label className="block text-xs font-medium text-slate-600 mb-1">Safety Report Title</label>
          <input
            type="text"
            value={reportTitle}
            onChange={(e) => setReportTitle(e.target.value)}
            className="w-full max-w-lg rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
          />
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => void handleGenerate('csv')}
            disabled={generating}
            className="px-3.5 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-slate-800 text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <FileSpreadsheet className="w-4 h-4 text-teal-600" />
            Export Events CSV
          </button>
          <button
            onClick={() => void handleGenerate('pdf')}
            disabled={generating}
            className="px-4 py-2 rounded-lg bg-[#0B1739] hover:bg-navy-800 text-white text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <FileText className="w-4 h-4 text-teal-400" />
            {generating ? 'Building Report...' : 'Generate PDF Safety Report'}
          </button>
        </div>
      </div>

      {summary && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="panel-card p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-1">PET Distribution (seconds)</h3>
              <p className="text-xs text-slate-500 mb-4">Time gap from first exit to second entry in conflict zones</p>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={summary.pet_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#0D9488" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-1">TTC Distribution (seconds)</h3>
              <p className="text-xs text-slate-500 mb-4">Minimum predicted time to envelope collision</p>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={summary.ttc_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#2563EB" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-1">Tracked Road User Distribution</h3>
              <p className="text-xs text-slate-500 mb-4">Disambiguated semantic classes across completed jobs</p>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={summary.road_user_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="class_name" tick={{ fontSize: 11 }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#1D4ED8" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">Reviewer Validation Counts</h3>
              <div className="grid grid-cols-2 gap-3 text-center">
                {Object.entries(summary.review_counts).map(([k, v]) => (
                  <div key={k} className="p-4 rounded-lg bg-slate-50 border border-slate-200">
                    <div className="text-xs text-slate-500 capitalize">{k.replace('_', ' ')}</div>
                    <div className="text-2xl font-bold text-slate-900 mt-1">{v}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Location / Video Comparisons */}
          <div className="panel-card p-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">Location &amp; Scenario Comparisons</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3">Location / Video</th>
                    <th className="py-2 pr-3">Source</th>
                    <th className="py-2 pr-3">Tracked Users</th>
                    <th className="py-2 pr-3">Eligible Pairs</th>
                    <th className="py-2 pr-3">Near-Misses</th>
                    <th className="py-2 pr-3">Critical</th>
                    <th className="py-2">Rate / 100 Eligible</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {summary.location_comparisons.map((loc) => (
                    <tr key={loc.video_id}>
                      <td className="py-2.5 pr-3 font-medium text-slate-800">{loc.location_name}</td>
                      <td className="py-2.5 pr-3">{loc.source_type}</td>
                      <td className="py-2.5 pr-3 font-mono">{loc.tracks}</td>
                      <td className="py-2.5 pr-3 font-mono">{loc.eligible_interactions}</td>
                      <td className="py-2.5 pr-3 font-mono">{loc.near_misses}</td>
                      <td className="py-2.5 pr-3 font-mono text-red-700">{loc.critical}</td>
                      <td className="py-2.5 font-mono">{loc.rate_per_100}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* Generated Reports Archive */}
      <div className="panel-card p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Generated Safety Reports ({reports.length})</h3>
        {reports.length === 0 ? (
          <p className="text-xs text-slate-400">No reports exported yet. Click above to create a PDF or CSV report.</p>
        ) : (
          <div className="divide-y divide-slate-100">
            {reports.map((r) => (
              <div key={r.id} className="py-2.5 flex items-center justify-between text-xs">
                <div>
                  <span className="font-semibold text-slate-900">{r.title}</span>
                  <span className="ml-2 uppercase px-1.5 py-0.5 rounded bg-slate-100 text-slate-600">{r.report_type}</span>
                </div>
                <a
                  href={r.download_url}
                  className="px-3 py-1 rounded border border-slate-300 hover:bg-slate-50 font-medium inline-flex items-center gap-1"
                >
                  <Download className="w-3.5 h-3.5 text-blue-600" />
                  Download
                </a>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
