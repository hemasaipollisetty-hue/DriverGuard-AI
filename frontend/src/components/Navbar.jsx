import React from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import { Activity, History, LogOut, ShieldCheck, UserCog } from 'lucide-react';
import { clearAuth } from '../services/api';

export default function Navbar({ user, onLogout }) {
  const navigate = useNavigate();

  const handleLogout = () => {
    clearAuth();
    onLogout?.();
    navigate('/login');
  };

  const linkClass = ({ isActive }) =>
    `inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-sm font-medium transition ${
      isActive
        ? 'bg-sky-500/15 text-sky-300 border border-sky-500/30'
        : 'text-slate-300 hover:bg-cockpit-800 hover:text-white border border-transparent'
    }`;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-cockpit-950/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500 to-indigo-600 text-white shadow-lg shadow-sky-500/20">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-white sm:text-base">
              DriverGuard AI
            </h1>
            <p className="text-[11px] text-slate-400">
              Vision-Based Driver Monitoring System
            </p>
          </div>
        </div>

        <nav className="flex items-center gap-1.5">
          <NavLink to="/monitor" className={linkClass}>
            <Activity className="h-4 w-4" />
            <span>Live Monitor</span>
          </NavLink>
          <NavLink to="/history" className={linkClass}>
            <History className="h-4 w-4" />
            <span>Incidents</span>
          </NavLink>
          {user?.role === 'admin' && (
            <NavLink to="/admin" className={linkClass}>
              <UserCog className="h-4 w-4" />
              <span>Admin</span>
            </NavLink>
          )}
        </nav>

        <div className="flex items-center gap-3">
          <div className="hidden text-right sm:block">
            <p className="text-sm font-medium text-slate-200">{user?.full_name}</p>
            <p className="text-[11px] uppercase tracking-wider text-sky-400">{user?.role}</p>
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="btn-secondary !px-3 !py-2"
            title="Sign out"
          >
            <LogOut className="h-4 w-4" />
            <span className="hidden sm:inline">Logout</span>
          </button>
        </div>
      </div>
    </header>
  );
}
