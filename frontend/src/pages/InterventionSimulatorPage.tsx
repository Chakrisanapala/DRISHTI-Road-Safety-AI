import React, { useEffect, useState } from 'react';
import { AlertTriangle, Play, Sliders } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../services/api';
import type { JobItem, SourceFilter } from '../types/drishti';
import { RiskBadge } from '../components/Badges';

interface Props {
  sourceFilter: SourceFilter;
}

export const InterventionSimulatorPage: React.FC<Props> = ({ sourceFilter }) => {
  const [jobs, setJobs] = useState<JobItem[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>('');
  const [scenarioName, setScenarioName] = useState('Speed Calming + Leading Pedestrian Interval');
  const [speedScale, setSpeedScale] = useState(0.70);
  const [pedTimeShift, setPedTimeShift] = useState(1.2);
  const [crossingShiftM, setCrossingShiftM] = useState(0.0);
  const [gapDeltaSec, setGapDeltaSec] = useState(0.0);

  const [result, setResult] = useState<Record<string, any> | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .listJobs(sourceFilter)
      .then((list) => {
        const calDone = list.filter((j) => j.status === 'completed' && j.is_calibrated_run);
        setJobs(calDone);
        if (calDone.length > 0 && !calDone.some((j) => j.id === selectedJobId)) {
          setSelectedJobId(calDone[0].id);
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load calibrated jobs'));
  }, [sourceFilter]);

  const handleRun = async () => {
    if (!selectedJobId) return;
    try {
      setRunning(true);
      setError(null);
      const res = await api.runSimulation({
        job_id: selectedJobId,
        name: scenarioName,
        speed_scale_factor: speedScale,
        pedestrian_time_shift_sec: pedTimeShift,
        crossing_shift_m: crossingShiftM,
        interaction_gap_delta_sec: gapDeltaSec,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Simulation failed');
    } finally {
      setRunning(false);
    }
  };

  const orig = result?.original as Record<string, any> | undefined;
  const sim = result?.simulated as Record<string, any> | undefined;
  const deltas = result?.deltas as Record<string, any> | undefined;

  const chartData =
    orig && sim
      ? [
          { metric: 'Near-Misses', Original: orig.near_miss_count, Hypothetical: sim.near_miss_count },
          { metric: 'Critical', Original: orig.critical_count, Hypothetical: sim.critical_count },
          { metric: 'Min TTC (s)', Original: orig.min_ttc_sec ?? 0, Hypothetical: sim.min_ttc_sec ?? 0 },
          { metric: 'Min PET (s)', Original: orig.min_pet_sec ?? 0, Hypothetical: sim.min_pet_sec ?? 0 },
        ]
      : [];

  return (
    <div className="space-y-6">
      <div className="panel-card p-4 bg-amber-50 border-amber-300 flex items-start gap-3 text-amber-950">
        <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div className="text-xs leading-relaxed">
          <strong>Experimental Hypothetical Counterfactual Tool:</strong> Recalculates TTC, PET, and spatial separation by rescaling calibrated trajectories under simplified kinematic assumptions. Simulated outputs are strictly <strong>hypothetical</strong> and do not imply causal effectiveness or real-world crash-reduction percentages.
        </div>
      </div>

      {error && <div className="panel-card p-3 bg-red-50 border-red-200 text-red-800 text-xs">{error}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 panel-card p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <Sliders className="w-4 h-4 text-teal-600" />
            Intervention Parameters
          </h3>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Calibrated Baseline Job</label>
            <select
              value={selectedJobId}
              onChange={(e) => setSelectedJobId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white"
            >
              {jobs.length === 0 && <option value="">No calibrated jobs available</option>}
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.video_name || j.video_id} ({j.near_miss_count} events)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Scenario Label</label>
            <input
              type="text"
              value={scenarioName}
              onChange={(e) => setScenarioName(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Vehicle Approach Speed Scale: <strong>{speedScale.toFixed(2)}×</strong> ({((speedScale - 1) * 100).toFixed(0)}%)
            </label>
            <input
              type="range"
              min={0.45}
              max={1.25}
              step={0.05}
              value={speedScale}
              onChange={(e) => setSpeedScale(parseFloat(e.target.value))}
              className="w-full accent-blue-600"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Pedestrian Crossing Timing Shift: <strong>{pedTimeShift >= 0 ? '+' : ''}{pedTimeShift.toFixed(1)} s</strong>
            </label>
            <input
              type="range"
              min={-4.0}
              max={4.0}
              step={0.2}
              value={pedTimeShift}
              onChange={(e) => setPedTimeShift(parseFloat(e.target.value))}
              className="w-full accent-teal-600"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Crosswalk Location Offset: <strong>{crossingShiftM >= 0 ? '+' : ''}{crossingShiftM.toFixed(1)} m</strong>
            </label>
            <input
              type="range"
              min={-8.0}
              max={8.0}
              step={0.5}
              value={crossingShiftM}
              onChange={(e) => setCrossingShiftM(parseFloat(e.target.value))}
              className="w-full accent-blue-600"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Additional Interaction Gap Buffer: <strong>{gapDeltaSec >= 0 ? '+' : ''}{gapDeltaSec.toFixed(1)} s</strong>
            </label>
            <input
              type="range"
              min={-3.0}
              max={3.0}
              step={0.2}
              value={gapDeltaSec}
              onChange={(e) => setGapDeltaSec(parseFloat(e.target.value))}
              className="w-full accent-teal-600"
            />
          </div>

          <button
            onClick={() => void handleRun()}
            disabled={!selectedJobId || running}
            className="w-full py-2.5 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-sm font-semibold inline-flex items-center justify-center gap-2 disabled:opacity-50"
          >
            <Play className="w-4 h-4" />
            {running ? 'Recalculating TTC & PET...' : 'Run Hypothetical Simulation'}
          </button>
        </div>

        <div className="lg:col-span-8 space-y-5">
          {result && orig && sim ? (
            <>
              <div className="panel-card p-5 space-y-4">
                <div className="flex items-center justify-between flex-wrap gap-2">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Hypothetical Outcome Comparison: {result.name as string}
                  </h3>
                  <span className="px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-900 text-xs font-semibold">
                    HYPOTHETICAL SIMULATION
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <div className="text-[11px] text-slate-500">Near-Miss Events</div>
                    <div className="text-lg font-bold text-slate-900">
                      {orig.near_miss_count} → <span className="text-teal-700">{sim.near_miss_count}</span>
                    </div>
                    <div className="text-[11px] text-slate-500">Δ {deltas?.near_miss_count_delta}</div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <div className="text-[11px] text-slate-500">Critical Events</div>
                    <div className="text-lg font-bold text-slate-900">
                      {orig.critical_count} → <span className="text-teal-700">{sim.critical_count}</span>
                    </div>
                    <div className="text-[11px] text-slate-500">Δ {deltas?.critical_count_delta}</div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <div className="text-[11px] text-slate-500">Min TTC (s)</div>
                    <div className="text-lg font-bold font-mono text-slate-900">
                      {orig.min_ttc_sec ?? '—'} → {sim.min_ttc_sec ?? '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Δ {deltas?.min_ttc_delta_sec !== null && deltas?.min_ttc_delta_sec !== undefined ? `${deltas.min_ttc_delta_sec > 0 ? '+' : ''}${deltas.min_ttc_delta_sec}s` : '—'}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <div className="text-[11px] text-slate-500">Min PET (s)</div>
                    <div className="text-lg font-bold font-mono text-slate-900">
                      {orig.min_pet_sec ?? '—'} → {sim.min_pet_sec ?? '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Δ {deltas?.min_pet_delta_sec !== null && deltas?.min_pet_delta_sec !== undefined ? `${deltas.min_pet_delta_sec > 0 ? '+' : ''}${deltas.min_pet_delta_sec}s` : '—'}
                    </div>
                  </div>
                </div>

                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="metric" tick={{ fontSize: 12 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="Original" fill="#64748B" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Hypothetical" fill="#0D9488" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                {/* Modified events list */}
                <div className="space-y-2">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Hypothetical Re-Evaluated Interactions ({(sim.events as Array<any>).length})
                  </h4>
                  {(sim.events as Array<any>).length === 0 ? (
                    <p className="text-xs text-emerald-700 bg-emerald-50 p-3 rounded-lg border border-emerald-200">
                      Under these hypothetical assumptions, all evaluated pairs fell outside surrogate conflict thresholds.
                    </p>
                  ) : (
                    (sim.events as Array<any>).map((ev, idx) => (
                      <div key={idx} className="p-2.5 rounded-lg border border-slate-200 text-xs flex items-center justify-between gap-2">
                        <div>
                          <RiskBadge level={ev.risk_level} />{' '}
                          <span className="ml-2 text-slate-700">{ev.explanation_text}</span>
                        </div>
                        <div className="font-mono text-slate-600 shrink-0">
                          TTC: {ev.min_ttc_sec ?? '—'}s · PET: {ev.pet_sec ?? '—'}s
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>

              <div className="panel-card p-4">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">
                  Stated Assumptions &amp; Limitations
                </h4>
                <ul className="list-disc pl-5 space-y-1 text-xs text-slate-600">
                  {(result.assumptions as string[]).map((a, idx) => (
                    <li key={idx}>{a}</li>
                  ))}
                </ul>
              </div>
            </>
          ) : (
            <div className="panel-card p-12 text-center text-sm text-slate-400">
              Adjust speed, timing, or crosswalk geometry controls on the left and run the simulation to compare surrogate safety measures.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
