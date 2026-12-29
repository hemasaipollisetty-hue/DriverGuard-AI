import React from 'react';

const LEVEL_META = {
  normal: { label: 'Normal', color: 'text-emerald-400', bar: 'bg-emerald-500', ring: 'border-emerald-500/40' },
  warning: { label: 'Caution', color: 'text-yellow-400', bar: 'bg-yellow-400', ring: 'border-yellow-500/40' },
  high: { label: 'High Risk', color: 'text-amber-400', bar: 'bg-amber-500', ring: 'border-amber-500/40' },
  critical: { label: 'Critical', color: 'text-rose-400', bar: 'bg-rose-500', ring: 'border-rose-500/60' },
};

export default function RiskGauge({ risk, drowsiness, alcohol, distress }) {
  const score = Math.round(risk?.overall_score ?? 0);
  const level = risk?.level ?? 'normal';
  const meta = LEVEL_META[level] || LEVEL_META.normal;

  const modules = [
    {
      label: 'Drowsiness / Sleep',
      value: Math.round(drowsiness?.score ?? 0),
      color: 'bg-sky-500',
      sub: drowsiness?.status ? drowsiness.status.replace(/_/g, ' ') : 'idle',
    },
    {
      label: 'Alcohol-Risk Cues',
      value: Math.round(alcohol?.score ?? 0),
      color: 'bg-amber-500',
      sub: alcohol?.yolo_available ? alcohol.engine : 'behavioral only',
    },
    {
      label: 'Distress / Posture',
      value: Math.round(distress?.score ?? 0),
      color: 'bg-rose-500',
      sub: distress?.status ? distress.status.replace(/_/g, ' ') : 'idle',
    },
  ];

  return (
    <div className={`card border p-5 ${meta.ring}`}>
      <div className="flex items-center justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Composite Driver Risk Score
          </p>
          <div className="mt-1 flex items-baseline gap-2">
            <span className={`text-4xl font-bold tabular-nums ${meta.color}`}>{score}</span>
            <span className="text-sm text-slate-500">/ 100</span>
          </div>
          <p className={`mt-1 text-xs font-semibold uppercase tracking-wider ${meta.color}`}>
            Status: {meta.label}
          </p>
        </div>

        <div className="relative h-20 w-20 shrink-0">
          <svg viewBox="0 0 36 36" className="h-full w-full -rotate-90">
            <path
              className="stroke-slate-800"
              strokeWidth="3.5"
              fill="none"
              d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
            />
            <path
              className="transition-all duration-300"
              stroke={
                level === 'critical'
                  ? '#f43f5e'
                  : level === 'high'
                  ? '#f59e0b'
                  : level === 'warning'
                  ? '#eab308'
                  : '#10b981'
              }
              strokeWidth="3.5"
              strokeLinecap="round"
              strokeDasharray={`${Math.min(100, Math.max(0, score))}, 100`}
              fill="none"
              d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
            />
          </svg>
          <span className="absolute inset-0 flex items-center justify-center text-xs font-bold text-slate-200">
            {score}%
          </span>
        </div>
      </div>

      <div className="mt-5 space-y-3.5">
        {modules.map((m) => (
          <div key={m.label}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">{m.label}</span>
              <span className="tabular-nums text-slate-400">
                {m.value}/100 · <span className="capitalize">{m.sub}</span>
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full rounded-full transition-all duration-300 ${m.color}`}
                style={{ width: `${Math.min(100, Math.max(0, m.value))}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
