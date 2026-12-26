import React, { useEffect, useState } from 'react';
import { Check, Download, Flag, Search, X } from 'lucide-react';
import { api } from '../services/api';
import type { NearMissEventItem, SourceFilter } from '../types/drishti';
import { ReviewBadge, RiskBadge, SourceBadge } from '../components/Badges';

interface Props {
  sourceFilter: SourceFilter;
  initialEventId?: string;
}

export const NearMissExplorerPage: React.FC<Props> = ({ sourceFilter, initialEventId }) => {
  const [events, setEvents] = useState<NearMissEventItem[]>([]);
  const [selectedId, setSelectedId] = useState<string>(initialEventId || '');
  const [detail, setDetail] = useState<{
    event: NearMissEventItem;
    trajectories: {
      track_a: Array<{ t: number; u: number; v: number; x: number | null; y: number | null; speed_mps: number | null }>;
      track_b: Array<{ t: number; u: number; v: number; x: number | null; y: number | null; speed_mps: number | null }>;
    };
    reviews: Array<{ id: string; status: string; reviewer_name: string; notes: string; created_at: string }>;
  } | null>(null);

  const [search, setSearch] = useState('');
  const [riskFilter, setRiskFilter] = useState('all');
  const [userFilter, setUserFilter] = useState('all');
  const [reviewFilter, setReviewFilter] = useState('all');
  const [reviewerName, setReviewerName] = useState('Traffic Safety Engineer');
  const [reviewNotes, setReviewNotes] = useState('');
  const [replayIdx, setReplayIdx] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const loadEvents = async () => {
    try {
      const list = await api.listEvents({
        q: search || undefined,
        risk_level: riskFilter,
        road_user: userFilter,
        review_status: reviewFilter,
        source_filter: sourceFilter,
      });
      setEvents(list);
      if (initialEventId && list.some((e) => e.id === initialEventId)) {
        setSelectedId(initialEventId);
      } else if (!selectedId && list.length > 0) {
        setSelectedId(list[0].id);
      } else if (selectedId && !list.some((e) => e.id === selectedId)) {
        setSelectedId(list[0]?.id || '');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load events');
    }
  };

  useEffect(() => {
    void loadEvents();
  }, [sourceFilter, riskFilter, userFilter, reviewFilter]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    void api
      .getEventDetail(selectedId)
      .then((res) => {
        setDetail(res);
        setReplayIdx(0);
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load event evidence'));
  }, [selectedId]);

  const handleReview = async (status: 'confirmed' | 'rejected' | 'false_positive') => {
    if (!detail) return;
    try {
      await api.reviewEvent(detail.event.id, status, reviewerName, reviewNotes);
      setReviewNotes('');
      await Promise.all([loadEvents(), api.getEventDetail(detail.event.id).then(setDetail)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Review update failed');
    }
  };

  const trajA = detail?.trajectories.track_a || [];
  const trajB = detail?.trajectories.track_b || [];
  const maxSteps = Math.max(trajA.length, trajB.length, 1);

  return (
    <div className="space-y-5">
      {error && <div className="panel-card p-3 bg-red-50 border-red-200 text-red-800 text-xs">{error}</div>}

      {/* Filter Bar */}
      <div className="panel-card p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void loadEvents();
            }}
            placeholder="Search events, road users, explanations..."
            className="w-full pl-9 pr-3 py-1.5 rounded-lg border border-slate-300 text-sm"
          />
        </div>
        <select
          value={riskFilter}
          onChange={(e) => setRiskFilter(e.target.value)}
          className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm bg-white"
        >
          <option value="all">All Severities</option>
          <option value="Critical">Critical</option>
          <option value="High">High</option>
          <option value="Moderate">Moderate</option>
          <option value="Low">Low</option>
          <option value="Insufficient evidence">Insufficient evidence</option>
        </select>
        <select
          value={userFilter}
          onChange={(e) => setUserFilter(e.target.value)}
          className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm bg-white"
        >
          <option value="all">All Road Users</option>
          <option value="pedestrian">Pedestrians</option>
          <option value="motorcycle">Motorcycles</option>
          <option value="bicycle">Bicycles</option>
          <option value="ambiguous_person_rider">Ambiguous Rider</option>
        </select>
        <select
          value={reviewFilter}
          onChange={(e) => setReviewFilter(e.target.value)}
          className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm bg-white"
        >
          <option value="all">All Review States</option>
          <option value="unreviewed">Unreviewed</option>
          <option value="confirmed">Confirmed</option>
          <option value="rejected">Rejected</option>
          <option value="false_positive">False Positive</option>
        </select>
        <button
          onClick={() => void loadEvents()}
          className="px-3.5 py-1.5 rounded-lg bg-[#2563EB] text-white text-sm font-medium"
        >
          Apply
        </button>
      </div>

      {/* Main Split: Event List + Investigation Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 panel-card p-4 space-y-2 max-h-[760px] overflow-y-auto">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">
            Detected Interactions ({events.length})
          </div>
          {events.length === 0 ? (
            <div className="py-12 text-center text-sm text-slate-400">No near-miss events match current filters.</div>
          ) : (
            events.map((ev) => (
              <button
                key={ev.id}
                onClick={() => setSelectedId(ev.id)}
                className={`w-full text-left p-3 rounded-lg border transition flex gap-3 ${
                  selectedId === ev.id
                    ? 'bg-blue-50/70 border-blue-400'
                    : 'bg-white border-slate-200 hover:bg-slate-50'
                }`}
              >
                {ev.evidence_image_url ? (
                  <img
                    src={ev.evidence_image_url}
                    alt={ev.id}
                    className="w-20 h-14 object-cover rounded border border-slate-200 shrink-0"
                  />
                ) : (
                  <div className="w-20 h-14 bg-slate-100 rounded border border-slate-200 shrink-0" />
                )}
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <RiskBadge level={ev.risk_level} />
                    <ReviewBadge status={ev.review_status} />
                    <span className="text-[11px] font-mono text-slate-500 ml-auto">
                      @{ev.peak_timestamp_sec.toFixed(1)}s
                    </span>
                  </div>
                  <div className="text-xs font-semibold text-slate-800 mt-1 truncate">
                    #{ev.track_id_a} {ev.role_a} vs #{ev.track_id_b} {ev.role_b}
                  </div>
                  <p className="text-[11px] text-slate-600 line-clamp-2 mt-0.5">{ev.explanation_text}</p>
                </div>
              </button>
            ))
          )}
        </div>

        {/* Right Investigation View */}
        <div className="lg:col-span-7 space-y-5">
          {detail ? (
            <>
              <div className="panel-card p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 flex-wrap">
                    <RiskBadge level={detail.event.risk_level} />
                    <SourceBadge sourceType={detail.event.source_type} />
                    <ReviewBadge status={detail.event.review_status} />
                    <span className="text-xs font-mono text-slate-500">{detail.event.id}</span>
                  </div>
                  {detail.event.evidence_image_url && (
                    <a
                      href={`/api/events/${detail.event.id}/export-evidence`}
                      download
                      className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium hover:bg-slate-50 inline-flex items-center gap-1.5"
                    >
                      <Download className="w-3.5 h-3.5 text-teal-600" />
                      Export Privacy-Masked Evidence
                    </a>
                  )}
                </div>

                {/* Explanation & Surrogate Metrics */}
                <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200">
                  <p className="text-sm font-medium text-slate-900">{detail.event.explanation_text}</p>
                  <p className="text-xs text-slate-500 mt-1.5">{detail.event.limitations_text}</p>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                  <div className="p-2.5 rounded-lg border border-slate-200">
                    <div className="text-[11px] text-slate-500">Min TTC</div>
                    <div className="text-base font-bold font-mono text-slate-900">
                      {detail.event.min_ttc_sec !== null ? `${detail.event.min_ttc_sec.toFixed(2)}s` : '—'}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg border border-slate-200">
                    <div className="text-[11px] text-slate-500">PET</div>
                    <div className="text-base font-bold font-mono text-slate-900">
                      {detail.event.simultaneous_occupancy
                        ? '0.00s (Sim.)'
                        : detail.event.pet_sec !== null
                        ? `${detail.event.pet_sec.toFixed(2)}s`
                        : '—'}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg border border-slate-200">
                    <div className="text-[11px] text-slate-500">Pred. Separation</div>
                    <div className="text-base font-bold font-mono text-slate-900">
                      {detail.event.min_predicted_separation_m !== null
                        ? `${detail.event.min_predicted_separation_m.toFixed(2)} m`
                        : '—'}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg border border-slate-200">
                    <div className="text-[11px] text-slate-500">Confidence</div>
                    <div className="text-base font-bold font-mono text-slate-900">
                      {(detail.event.confidence_score * 100).toFixed(0)}%
                    </div>
                  </div>
                </div>

                {/* Evidence Clip or Snapshot */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <div className="text-xs font-medium text-slate-600 mb-1">Privacy-Masked Peak Frame</div>
                    {detail.event.evidence_image_url ? (
                      <img
                        src={detail.event.evidence_image_url}
                        alt="Evidence snapshot"
                        className="w-full rounded-lg border border-slate-200"
                      />
                    ) : (
                      <div className="h-40 rounded-lg bg-slate-100 flex items-center justify-center text-xs text-slate-400">
                        No snapshot saved
                      </div>
                    )}
                  </div>
                  <div>
                    <div className="text-xs font-medium text-slate-600 mb-1">Short Event Video Replay</div>
                    {detail.event.evidence_clip_url ? (
                      <video
                        key={detail.event.evidence_clip_url}
                        src={detail.event.evidence_clip_url}
                        controls
                        className="w-full rounded-lg border border-slate-200 bg-black"
                      />
                    ) : (
                      <div className="h-40 rounded-lg bg-slate-100 flex items-center justify-center text-xs text-slate-400">
                        Short clip unavailable
                      </div>
                    )}
                  </div>
                </div>

                {/* Trajectory Replay SVG */}
                <div>
                  <div className="flex items-center justify-between text-xs text-slate-600 mb-1">
                    <span>Interactive Trajectory Scrubber (Image Coordinates)</span>
                    <span className="font-mono">
                      Step {replayIdx + 1} / {maxSteps}
                    </span>
                  </div>
                  <svg viewBox="0 0 1280 720" className="w-full h-44 bg-slate-900 rounded-lg border border-slate-700">
                    {trajA.length >= 2 && (
                      <polyline
                        fill="none"
                        stroke="#3B82F6"
                        strokeWidth={4}
                        points={trajA.map((p) => `${p.u},${p.v}`).join(' ')}
                      />
                    )}
                    {trajB.length >= 2 && (
                      <polyline
                        fill="none"
                        stroke="#14B8A6"
                        strokeWidth={4}
                        points={trajB.map((p) => `${p.u},${p.v}`).join(' ')}
                      />
                    )}
                    {trajA[Math.min(replayIdx, trajA.length - 1)] && (
                      <circle
                        cx={trajA[Math.min(replayIdx, trajA.length - 1)].u}
                        cy={trajA[Math.min(replayIdx, trajA.length - 1)].v}
                        r={14}
                        fill="#3B82F6"
                        stroke="#FFFFFF"
                        strokeWidth={3}
                      />
                    )}
                    {trajB[Math.min(replayIdx, trajB.length - 1)] && (
                      <circle
                        cx={trajB[Math.min(replayIdx, trajB.length - 1)].u}
                        cy={trajB[Math.min(replayIdx, trajB.length - 1)].v}
                        r={14}
                        fill="#14B8A6"
                        stroke="#FFFFFF"
                        strokeWidth={3}
                      />
                    )}
                    <circle
                      cx={detail.event.image_u}
                      cy={detail.event.image_v}
                      r={10}
                      fill="none"
                      stroke="#EF4444"
                      strokeWidth={3}
                    />
                  </svg>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, maxSteps - 1)}
                    value={replayIdx}
                    onChange={(e) => setReplayIdx(parseInt(e.target.value, 10))}
                    className="w-full mt-2 accent-blue-600"
                  />
                </div>
              </div>

              {/* Reviewer Confirmation / Rejection / False-Positive */}
              <div className="panel-card p-5 space-y-3">
                <h4 className="text-sm font-semibold text-slate-900">Human-in-the-Loop Validation</h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <input
                    type="text"
                    value={reviewerName}
                    onChange={(e) => setReviewerName(e.target.value)}
                    placeholder="Reviewer name"
                    className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                  />
                  <input
                    type="text"
                    value={reviewNotes}
                    onChange={(e) => setReviewNotes(e.target.value)}
                    placeholder="Audit notes (optional)"
                    className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                  />
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    onClick={() => void handleReview('confirmed')}
                    className="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold inline-flex items-center gap-1.5"
                  >
                    <Check className="w-3.5 h-3.5" /> Confirm True Near-Miss
                  </button>
                  <button
                    onClick={() => void handleReview('false_positive')}
                    className="px-3.5 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-semibold inline-flex items-center gap-1.5"
                  >
                    <Flag className="w-3.5 h-3.5" /> Record False Positive
                  </button>
                  <button
                    onClick={() => void handleReview('rejected')}
                    className="px-3.5 py-1.5 rounded-lg bg-slate-600 hover:bg-slate-700 text-white text-xs font-semibold inline-flex items-center gap-1.5"
                  >
                    <X className="w-3.5 h-3.5" /> Reject
                  </button>
                </div>
                {detail.reviews.length > 0 && (
                  <div className="pt-2 border-t border-slate-100 space-y-1">
                    {detail.reviews.map((r) => (
                      <div key={r.id} className="text-xs text-slate-600">
                        <strong className="capitalize">{r.status.replace('_', ' ')}</strong> by {r.reviewer_name}
                        {r.notes ? ` — "${r.notes}"` : ''}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="panel-card p-12 text-center text-slate-400 text-sm">
              Select a detected near-miss event to inspect TTC/PET evidence, replay trajectories, and record review decisions.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
