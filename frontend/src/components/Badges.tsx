import React from 'react';

export const RiskBadge: React.FC<{ level: string }> = ({ level }) => {
  const styles: Record<string, string> = {
    Critical: 'bg-red-100 text-red-800 border-red-200',
    High: 'bg-orange-100 text-orange-800 border-orange-200',
    Moderate: 'bg-amber-100 text-amber-800 border-amber-200',
    Low: 'bg-blue-100 text-blue-800 border-blue-200',
    'Insufficient evidence': 'bg-slate-100 text-slate-700 border-slate-300',
    Normal: 'bg-emerald-100 text-emerald-800 border-emerald-200',
  };
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border ${
        styles[level] || 'bg-slate-100 text-slate-700 border-slate-200'
      }`}
    >
      {level}
    </span>
  );
};

export const SourceBadge: React.FC<{ sourceType: string }> = ({ sourceType }) => {
  const isSynthetic = sourceType === 'synthetic_demo';
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium border ${
        isSynthetic
          ? 'bg-indigo-50 text-indigo-700 border-indigo-200'
          : 'bg-teal-50 text-teal-800 border-teal-200'
      }`}
    >
      {isSynthetic ? 'Synthetic Demo' : sourceType === 'real_sample' ? 'Public Sample' : 'Real Video'}
    </span>
  );
};

export const ReviewBadge: React.FC<{ status: string }> = ({ status }) => {
  const map: Record<string, string> = {
    confirmed: 'bg-emerald-100 text-emerald-800 border-emerald-200',
    rejected: 'bg-slate-100 text-slate-600 border-slate-300',
    false_positive: 'bg-amber-100 text-amber-800 border-amber-200',
    unreviewed: 'bg-blue-50 text-blue-700 border-blue-200',
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium border capitalize ${
        map[status] || map.unreviewed
      }`}
    >
      {status.replace('_', ' ')}
    </span>
  );
};
