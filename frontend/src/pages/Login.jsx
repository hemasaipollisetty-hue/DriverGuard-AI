import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Eye, EyeOff, Lock, Mail, ShieldCheck, User, Car } from 'lucide-react';
import { api, saveAuth } from '../services/api';

export default function Login({ onAuthSuccess }) {
  const navigate = useNavigate();
  const [mode, setMode] = useState('login'); // login | register
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const [form, setForm] = useState({
    email: '',
    password: '',
    full_name: '',
    vehicle_plate: '',
    vehicle_model: '',
    emergency_contact_name: '',
    emergency_contact_email: '',
    emergency_contact_phone: '',
  });

  const update = (key) => (e) => setForm((prev) => ({ ...prev, [key]: e.target.value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      let data;
      if (mode === 'login') {
        data = await api.login(form.email, form.password);
      } else {
        const payload = {
          email: form.email,
          password: form.password,
          full_name: form.full_name,
          vehicle_plate: form.vehicle_plate || null,
          vehicle_model: form.vehicle_model || null,
          emergency_contact_name: form.emergency_contact_name || null,
          emergency_contact_email: form.emergency_contact_email || null,
          emergency_contact_phone: form.emergency_contact_phone || null,
        };
        data = await api.register(payload);
      }
      saveAuth(data.access_token, data.user);
      onAuthSuccess(data.user);
      navigate(data.user.role === 'admin' ? '/admin' : '/monitor');
    } catch (err) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-cockpit-950 px-4 py-10">
      <div className="grid w-full max-w-5xl overflow-hidden rounded-3xl border border-slate-800 bg-cockpit-900 shadow-2xl lg:grid-cols-2">
        {/* Left branding & ethics panel */}
        <div className="relative flex flex-col justify-between bg-gradient-to-br from-cockpit-800 via-cockpit-900 to-indigo-950/60 p-8 sm:p-10">
          <div>
            <div className="inline-flex items-center gap-3 rounded-2xl border border-sky-500/30 bg-sky-500/10 px-4 py-2 text-sky-300">
              <ShieldCheck className="h-5 w-5" />
              <span className="text-xs font-bold uppercase tracking-widest">DriverGuard AI</span>
            </div>
            <h1 className="mt-6 text-2xl font-bold leading-tight text-white sm:text-3xl">
              Vision-Based Driver Monitoring &amp; Alert System
            </h1>
            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              Multi-model real-time safety platform combining facial landmark drowsiness analytics
              (EAR, MAR, head pose), YOLOv8/YOLO11 alcohol-container risk detection with behavioral
              sway tracking, and posture/unresponsiveness distress monitoring.
            </p>
          </div>

          <div className="mt-8 space-y-3 rounded-2xl border border-slate-700/60 bg-cockpit-950/60 p-4 text-xs text-slate-300">
            <p className="font-semibold text-sky-300">Research &amp; Safety Transparency</p>
            <p>
              • Visual alcohol cues indicate <strong>suspected impairment risk only</strong> — a
              camera cannot measure BAC or confirm alcohol intake.
            </p>
            <p>
              • Cardiac distress monitoring <strong>cannot diagnose a heart attack</strong> — alerts
              flag prolonged head drooping or unresponsiveness requiring medical assessment.
            </p>
            <p className="pt-1 text-slate-400">
              Sign in with your registered account, or create a new driver profile using the
              Register Driver tab. For optional local evaluation accounts, configure{' '}
              <code>SEED_DEMO_USERS=true</code> and your own credentials in <code>.env</code>.
            </p>
          </div>
        </div>

        {/* Right form panel */}
        <div className="p-8 sm:p-10">
          <div className="mb-6 flex rounded-xl border border-slate-800 bg-cockpit-950 p-1">
            <button
              type="button"
              onClick={() => {
                setMode('login');
                setError('');
              }}
              className={`flex-1 rounded-lg py-2 text-sm font-semibold transition ${
                mode === 'login' ? 'bg-sky-500 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('register');
                setError('');
              }}
              className={`flex-1 rounded-lg py-2 text-sm font-semibold transition ${
                mode === 'register' ? 'bg-sky-500 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              Register Driver
            </button>
          </div>

          {error && (
            <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-950/50 px-4 py-2.5 text-sm text-rose-200">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'register' && (
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">Full Name</label>
                <div className="relative">
                  <User className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-500" />
                  <input
                    required
                    type="text"
                    value={form.full_name}
                    onChange={update('full_name')}
                    className="input-field pl-9"
                    placeholder="Alex Sharma"
                  />
                </div>
              </div>
            )}

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Email Address</label>
              <div className="relative">
                <Mail className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-500" />
                <input
                  required
                  type="email"
                  value={form.email}
                  onChange={update('email')}
                  className="input-field pl-9"
                  placeholder="you@example.com"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Password</label>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-500" />
                <input
                  required
                  type={showPassword ? 'text' : 'password'}
                  minLength={mode === 'register' ? 8 : 1}
                  value={form.password}
                  onChange={update('password')}
                  className="input-field pl-9 pr-10"
                  placeholder={mode === 'register' ? 'Minimum 8 characters' : 'Enter password'}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-3 top-2.5 text-slate-500 hover:text-slate-300"
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            {mode === 'register' && (
              <>
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">
                      Vehicle Plate (optional)
                    </label>
                    <div className="relative">
                      <Car className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-500" />
                      <input
                        type="text"
                        value={form.vehicle_plate}
                        onChange={update('vehicle_plate')}
                        className="input-field pl-9"
                        placeholder="KA-01-AB-1234"
                      />
                    </div>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">
                      Vehicle Model (optional)
                    </label>
                    <input
                      type="text"
                      value={form.vehicle_model}
                      onChange={update('vehicle_model')}
                      className="input-field"
                      placeholder="Sedan / SUV"
                    />
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">
                      Emergency Contact Name
                    </label>
                    <input
                      type="text"
                      value={form.emergency_contact_name}
                      onChange={update('emergency_contact_name')}
                      className="input-field"
                      placeholder="Contact name"
                    />
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">
                      Emergency Contact Email
                    </label>
                    <input
                      type="email"
                      value={form.emergency_contact_email}
                      onChange={update('emergency_contact_email')}
                      className="input-field"
                      placeholder="family@example.com"
                    />
                  </div>
                </div>
              </>
            )}

            <button type="submit" disabled={loading} className="btn-primary w-full !py-3">
              {loading
                ? 'Please wait...'
                : mode === 'login'
                ? 'Sign In to Dashboard'
                : 'Create Driver Account'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
