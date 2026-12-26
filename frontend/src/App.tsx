import React, { useState } from 'react';
import {
  BarChart3,
  Compass,
  Flame,
  FlaskConical,
  LayoutDashboard,
  Settings,
  ShieldAlert,
  Video,
} from 'lucide-react';
import { DrishtiLogo } from './components/DrishtiLogo';
import type { SourceFilter } from './types/drishti';
import { OverviewPage } from './pages/OverviewPage';
import { VideoAnalysisPage } from './pages/VideoAnalysisPage';
import { CalibrationStudioPage } from './pages/CalibrationStudioPage';
import { NearMissExplorerPage } from './pages/NearMissExplorerPage';
import { RiskHeatmapPage } from './pages/RiskHeatmapPage';
import { InterventionSimulatorPage } from './pages/InterventionSimulatorPage';
import { AnalyticsReportsPage } from './pages/AnalyticsReportsPage';
import { SettingsPage } from './pages/SettingsPage';

type PageId =
  | 'overview'
  | 'video'
  | 'calibration'
  | 'events'
  | 'heatmap'
  | 'simulator'
  | 'analytics'
  | 'settings';

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'overview', label: 'Overview Dashboard', icon: LayoutDashboard },
  { id: 'video', label: 'Video Analysis', icon: Video },
  { id: 'calibration', label: 'Calibration Studio', icon: Compass },
  { id: 'events', label: 'Near-Miss Explorer', icon: ShieldAlert },
  { id: 'heatmap', label: 'Risk Heatmap', icon: Flame },
  { id: 'simulator', label: 'Intervention Simulator', icon: FlaskConical },
  { id: 'analytics', label: 'Analytics & Reports', icon: BarChart3 },
  { id: 'settings', label: 'Data & Settings', icon: Settings },
];

export const App: React.FC = () => {
  const [page, setPage] = useState<PageId>('overview');
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all');
  const [selectedEventId, setSelectedEventId] = useState<string | undefined>(undefined);
  const [selectedJobId, setSelectedJobId] = useState<string | undefined>(undefined);

  const handleNavigate = (target: string, ctx?: { eventId?: string; jobId?: string }) => {
    if (ctx?.eventId) setSelectedEventId(ctx.eventId);
    if (ctx?.jobId) setSelectedJobId(ctx.jobId);
    setPage(target as PageId);
  };

  const activeItem = NAV_ITEMS.find((n) => n.id === page) || NAV_ITEMS[0];

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[#F5F7FB]">
      {/* Dark Navy Sidebar */}
      <aside className="w-full md:w-64 bg-[#0B1739] text-slate-100 flex flex-col shrink-0">
        <div className="p-5 border-b border-white/10 flex items-center gap-3">
          <DrishtiLogo className="w-10 h-10 shrink-0" />
          <div>
            <div className="text-base font-bold tracking-wider text-white">DRISHTI</div>
            <div className="text-[11px] text-teal-300 leading-tight">
              Near-Miss &amp; Road Safety AI
            </div>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = page === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setPage(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition ${
                  active
                    ? 'bg-[#2563EB] text-white shadow-sm'
                    : 'text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-white/10 text-[11px] text-slate-400 space-y-1">
          <div className="font-semibold text-slate-200">Two-Wheeler &amp; Pedestrian Safety</div>
          <div>IIT Madras Road Safety Challenge 2027</div>
          <div className="text-teal-400">Local CPU Execution · Privacy-First</div>
        </div>
      </aside>

      {/* Light Main Workspace */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="bg-white border-b border-slate-200 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-lg font-bold text-slate-900">{activeItem.label}</h1>
            <p className="text-xs text-slate-500">
              Detect the danger before it becomes an accident · Surrogate Safety Analytics
            </p>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-500">Data Scope:</span>
            <div className="inline-flex rounded-lg bg-slate-100 p-1 text-xs">
              {[
                { id: 'all', label: 'All Data' },
                { id: 'real', label: 'Real Footage' },
                { id: 'synthetic_demo', label: 'Synthetic Demo' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setSourceFilter(opt.id as SourceFilter)}
                  className={`px-3 py-1 rounded-md font-medium transition ${
                    sourceFilter === opt.id
                      ? 'bg-[#0B1739] text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-[1600px] w-full mx-auto">
          {page === 'overview' && <OverviewPage sourceFilter={sourceFilter} onNavigate={handleNavigate} />}
          {page === 'video' && <VideoAnalysisPage sourceFilter={sourceFilter} onNavigate={handleNavigate} />}
          {page === 'calibration' && <CalibrationStudioPage sourceFilter={sourceFilter} />}
          {page === 'events' && <NearMissExplorerPage sourceFilter={sourceFilter} initialEventId={selectedEventId} />}
          {page === 'heatmap' && <RiskHeatmapPage sourceFilter={sourceFilter} initialJobId={selectedJobId} />}
          {page === 'simulator' && <InterventionSimulatorPage sourceFilter={sourceFilter} />}
          {page === 'analytics' && <AnalyticsReportsPage sourceFilter={sourceFilter} />}
          {page === 'settings' && <SettingsPage />}
        </main>
      </div>
    </div>
  );
};

export default App;
