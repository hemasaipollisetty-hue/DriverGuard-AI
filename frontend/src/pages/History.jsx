import React, { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Download, Eye, Filter, X } from 'lucide-react';
import { CategoryBreakdownChart, DailyIncidentsBarChart } from '../components/Charts';
import { api } from '../services/api';

const SEV_BADGE = {
  critical: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
  high: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
  warning: 'bg-yellow-500/20 text-yellow-200 border-yellow-500/40',
};

export default function History() {
  const [incidents, setIncidents] = useState([]);
  const [stats, setStats] = useState(null);
  const [filters, setFilters] = useState({ category: '', severity: '', acknowledged: '' });
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState(null);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [incData, statData] = await Promise.all([
        api.listIncidents(filters),
        api.incidentStats(),
      ]);
      setIncidents(incData.incidents || []);
      setStats(statData);
    } catch (err) {
      setError(err.message || 'Failed to load incident history.');
    } finally {
      setLoading(false);
    }
  }, [filters]);

  useEffect(() => {
    load();
  }, [load]);

  const handleAcknowledge = async (id) => {
    try {
      await api.acknowledgeIncident(id);
      await load();
      if (selected?.id === id) {
        const refreshed = await api.incidentDetail(id);
        setSelected(refreshed);
      }
    } catch (err) {
      setError(err.message);
    }
  };

  const handleOpenDetail = async (id) => {
    try {
      const detail = await api.incidentDetail(id);
      setSelected(detail);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleExport = async () => {
    try {
      const blob = await api.exportIncidentsCsv();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'driver_incidents.csv';
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-bold text-white">Incident History &amp; Analytics</h2>
          <p className="text-xs text-slate-400">
            All recorded alerts persisted from real-time monitoring sessions.
          </p>
        </div>
        <button type="button" onClick={handleExport} className="btn-secondary">
          <Download className="h-4 w-4" />
          <span>Export CSV</span>
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/50 px-4 py-2.5 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* KPIs */}
      <div className="grid gap-4 sm:grid-cols-4">
        <KpiCard label="Total Incidents" value={stats?.total ?? 0} />
        <KpiCard label="Unacknowledged" value={stats?.unacknowledged ?? 0} accent="text-amber-400" />
        <KpiCard label="Drowsiness" value={stats?.by_category?.drowsiness ?? 0} accent="text-sky-400" />
        <KpiCard
          label="Distress / Alcohol"
          value={(stats?.by_category?.cardiac_distress ?? 0) + (stats?.by_category?.alcohol_risk ?? 0)}
          accent="text-rose-400"
        />
      </div>

      {/* Charts */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Incidents by Risk Category</h3>
          <CategoryBreakdownChart byCategory={stats?.by_category} />
        </div>
        <div className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Daily Incident Trend</h3>
          <DailyIncidentsBarChart timeline={stats?.daily_timeline} />
        </div>
      </div>

      {/* Filters */}
      <div className="card flex flex-wrap items-center gap-3 p-4">
        <Filter className="h-4 w-4 text-slate-400" />
        <select
          className="input-field !w-auto"
          value={filters.category}
          onChange={(e) => setFilters({ ...filters, category: e.target.value })}
        >
          <option value="">All Categories</option>
          <option value="drowsiness">Drowsiness</option>
          <option value="alcohol_risk">Alcohol Risk</option>
          <option value="cardiac_distress">Cardiac Distress</option>
        </select>
        <select
          className="input-field !w-auto"
          value={filters.severity}
          onChange={(e) => setFilters({ ...filters, severity: e.target.value })}
        >
          <option value="">All Severities</option>
          <option value="warning">Warning</option>
          <option value="high">High</option>
          <option value="critical">Critical</option>
        </select>
        <select
          className="input-field !w-auto"
          value={filters.acknowledged}
          onChange={(e) => setFilters({ ...filters, acknowledged: e.target.value })}
        >
          <option value="">Any Status</option>
          <option value="false">Unacknowledged</option>
          <option value="true">Acknowledged</option>
        </select>
      </div>

      {/* Table */}
      <div className="card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-cockpit-950/70 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">Timestamp</th>
                <th className="px-4 py-3">Driver</th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Severity</th>
                <th className="px-4 py-3">Score</th>
                <th className="px-4 py-3">Summary</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {loading ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-slate-400">
                    Loading incidents...
                  </td>
                </tr>
              ) : incidents.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-slate-500">
                    No incidents match your filter. Start a live monitoring session to record genuine detections.
                  </td>
                </tr>
              ) : (
                incidents.map((inc) => (
                  <tr key={inc.id} className="hover:bg-cockpit-800/40">
                    <td className="whitespace-nowrap px-4 py-3 text-slate-300">
                      {new Date(inc.detected_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-slate-200">{inc.driver_name || `User #${inc.user_id}`}</td>
                    <td className="px-4 py-3 capitalize text-slate-200">
                      {inc.category.replace(/_/g, ' ')}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`inline-block rounded-full border px-2.5 py-0.5 text-[10px] font-bold uppercase ${
                          SEV_BADGE[inc.severity] || SEV_BADGE.warning
                        }`}
                      >
                        {inc.severity}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-semibold tabular-nums text-slate-100">
                      {Math.round(inc.risk_score)}/100
                    </td>
                    <td className="max-w-xs truncate px-4 py-3 text-slate-300">{inc.summary}</td>
                    <td className="px-4 py-3">
                      {inc.acknowledged ? (
                        <span className="inline-flex items-center gap-1 text-emerald-400">
                          <CheckCircle2 className="h-3.5 w-3.5" /> Ack
                        </span>
                      ) : (
                        <span className="text-amber-300">Open</span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => handleOpenDetail(inc.id)}
                        className="mr-2 rounded-lg border border-slate-700 px-2.5 py-1 hover:bg-cockpit-700"
                        title="View details"
                      >
                        <Eye className="inline h-3.5 w-3.5" />
                      </button>
                      {!inc.acknowledged && (
                        <button
                          type="button"
                          onClick={() => handleAcknowledge(inc.id)}
                          className="rounded-lg bg-emerald-600/80 px-2.5 py-1 font-medium text-white hover:bg-emerald-500"
                        >
                          Acknowledge
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Detail Modal */}
      {selected && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="card max-h-[85vh] w-full max-w-2xl overflow-y-auto p-6">
            <div className="mb-4 flex items-start justify-between">
              <div>
                <h3 className="text-lg font-bold text-white">
                  Incident #{selected.id} — {selected.category.replace(/_/g, ' ')}
                </h3>
                <p className="text-xs text-slate-400">
                  {new Date(selected.detected_at).toLocaleString()} · Severity: {selected.severity.toUpperCase()}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="rounded-lg border border-slate-700 p-1.5 hover:bg-cockpit-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <p className="text-sm font-medium text-slate-100">{selected.summary}</p>
            {selected.disclaimer && (
              <div className="mt-3 rounded-xl border border-amber-500/30 bg-amber-950/40 p-3 text-xs text-amber-200">
                {selected.disclaimer}
              </div>
            )}

            <div className="mt-4">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Alert Delivery Audit Log
              </p>
              <div className="space-y-1.5 text-xs">
                {(selected.alert_logs || []).map((log) => (
                  <div
                    key={log.id}
                    className="flex flex-wrap items-center justify-between rounded-lg border border-slate-800 bg-cockpit-950/70 px-3 py-2"
                  >
                    <span className="font-semibold uppercase text-sky-300">{log.channel}</span>
                    <span className="text-slate-300">{log.delivery_status}</span>
                    <span className="w-full text-[11px] text-slate-400">{log.detail}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="mt-4">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Explainable Model Snapshot
              </p>
              <pre className="max-h-48 overflow-auto rounded-xl border border-slate-800 bg-cockpit-950 p-3 text-[11px] text-slate-300">
                {JSON.stringify(selected.explanation, null, 2)}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function KpiCard({ label, value, accent = 'text-white' }) {
  return (
    <div className="card p-4">
      <p className="text-xs text-slate-400">{label}</p>
      <p className={`mt-1 text-2xl font-bold tabular-nums ${accent}`}>{value}</p>
    </div>
  );
}
