import React, { useCallback, useEffect, useState } from 'react';
import { Bell, Cpu, Database, ShieldAlert, Users } from 'lucide-react';
import { CategoryBreakdownChart } from '../components/Charts';
import { api } from '../services/api';

export default function Admin() {
  const [summary, setSummary] = useState(null);
  const [drivers, setDrivers] = useState([]);
  const [monitorStatus, setMonitorStatus] = useState(null);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setError('');
    try {
      const [sum, drv, mon] = await Promise.all([
        api.adminSummary(),
        api.adminListDrivers(),
        api.monitorStatus(),
      ]);
      setSummary(sum);
      setDrivers(drv.drivers || []);
      setMonitorStatus(mon);
    } catch (err) {
      setError(err.message || 'Failed to load admin overview.');
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const toggleStatus = async (driver) => {
    try {
      await api.adminToggleDriverStatus(driver.id, !driver.is_active);
      await load();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
      <div>
        <h2 className="text-xl font-bold text-white">Administration &amp; System Readiness</h2>
        <p className="text-xs text-slate-400">
          Driver management, AI model status, notification channels, and safety thresholds.
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/50 px-4 py-2.5 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Totals */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <AdminStat icon={Users} label="Total Drivers" value={summary?.totals?.drivers ?? 0} />
        <AdminStat icon={Cpu} label="Active Sessions" value={summary?.totals?.active_sessions ?? 0} />
        <AdminStat icon={ShieldAlert} label="Total Incidents" value={summary?.totals?.incidents ?? 0} />
        <AdminStat
          icon={Bell}
          label="Unacknowledged Alerts"
          value={summary?.totals?.unacknowledged_incidents ?? 0}
        />
      </div>

      {/* Model Readiness + Category Chart */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="card space-y-4 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Database className="h-4 w-4 text-sky-400" />
            AI Runtime &amp; Notification Integrations
          </h3>
          <div className="space-y-2 text-xs">
            <StatusRow label="Database Backend" value={summary?.config?.database_backend || '—'} />
            <StatusRow
              label="Drowsiness Engine"
              value={monitorStatus?.drowsiness_engine || '—'}
              ok={monitorStatus?.mediapipe_installed}
            />
            <StatusRow
              label="YOLO Alcohol Status"
              value={monitorStatus?.yolo_status || '—'}
              ok={monitorStatus?.yolo_custom_weights_found}
            />
            <StatusRow
              label="Distress Engine"
              value={monitorStatus?.distress_engine || '—'}
              ok={true}
            />
            <StatusRow
              label="Email Alerts (SMTP)"
              value={summary?.channels?.email_smtp || '—'}
              ok={summary?.channels?.email_smtp === 'configured'}
            />
            <StatusRow
              label="Webhook Integration"
              value={summary?.channels?.webhook || '—'}
              ok={summary?.channels?.webhook === 'configured'}
            />
            <StatusRow
              label="Snapshot Persistence (Privacy)"
              value={summary?.config?.save_incident_snapshots ? 'enabled' : 'disabled (in-memory only)'}
              ok={!summary?.config?.save_incident_snapshots}
            />
          </div>

          {summary?.config?.using_default_secret && (
            <div className="rounded-xl border border-amber-500/40 bg-amber-950/40 p-3 text-xs text-amber-200">
              Warning: Running with the development default <code>JWT_SECRET_KEY</code>. Set a strong
              secret in <code>.env</code> before deployment.
            </div>
          )}
        </div>

        <div className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Fleet Incident Breakdown</h3>
          <CategoryBreakdownChart byCategory={summary?.by_category} />
        </div>
      </div>

      {/* Drivers Table */}
      <div className="card overflow-hidden">
        <div className="border-b border-slate-800 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-white">Registered Users &amp; Drivers</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-cockpit-950/70 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">Name</th>
                <th className="px-4 py-3">Email</th>
                <th className="px-4 py-3">Role</th>
                <th className="px-4 py-3">Vehicle</th>
                <th className="px-4 py-3">Sessions</th>
                <th className="px-4 py-3">Incidents</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {drivers.map((d) => (
                <tr key={d.id} className="hover:bg-cockpit-800/40">
                  <td className="px-4 py-3 font-medium text-slate-100">{d.full_name}</td>
                  <td className="px-4 py-3 text-slate-300">{d.email}</td>
                  <td className="px-4 py-3 uppercase text-sky-400">{d.role}</td>
                  <td className="px-4 py-3 text-slate-300">{d.vehicle_plate || '—'}</td>
                  <td className="px-4 py-3 tabular-nums text-slate-200">{d.session_count}</td>
                  <td className="px-4 py-3 tabular-nums text-slate-200">{d.incident_count}</td>
                  <td className="px-4 py-3">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold uppercase ${
                        d.is_active
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'bg-rose-500/20 text-rose-300'
                      }`}
                    >
                      {d.is_active ? 'Active' : 'Disabled'}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-right">
                    <button
                      type="button"
                      onClick={() => toggleStatus(d)}
                      className="rounded-lg border border-slate-700 px-3 py-1 hover:bg-cockpit-700"
                    >
                      {d.is_active ? 'Disable' : 'Enable'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Configured Thresholds */}
      {summary?.config?.thresholds && (
        <div className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Active Risk Engine Thresholds</h3>
          <div className="grid gap-3 sm:grid-cols-4 text-xs">
            {Object.entries(summary.config.thresholds).map(([k, v]) => (
              <div key={k} className="rounded-xl border border-slate-800 bg-cockpit-950/70 p-3">
                <p className="text-[11px] text-slate-400">{k.replace(/_/g, ' ')}</p>
                <p className="mt-1 font-semibold tabular-nums text-slate-100">{String(v)}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function AdminStat({ icon: Icon, label, value }) {
  return (
    <div className="card flex items-center gap-3.5 p-4">
      <div className="rounded-xl bg-sky-500/15 p-2.5 text-sky-400">
        <Icon className="h-5 w-5" />
      </div>
      <div>
        <p className="text-xs text-slate-400">{label}</p>
        <p className="text-2xl font-bold tabular-nums text-white">{value}</p>
      </div>
    </div>
  );
}

function StatusRow({ label, value, ok }) {
  return (
    <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-cockpit-950/70 px-3 py-2">
      <span className="text-slate-300">{label}</span>
      <span
        className={`font-semibold ${
          ok === undefined ? 'text-slate-200' : ok ? 'text-emerald-400' : 'text-amber-300'
        }`}
      >
        {value}
      </span>
    </div>
  );
}
