import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  HeartPulse,
  Play,
  RotateCcw,
  Save,
  Square,
  Volume2,
  VolumeX,
  Wine,
} from 'lucide-react';
import AlertBanner from '../components/AlertBanner';
import { RiskTimelineChart } from '../components/Charts';
import RiskGauge from '../components/RiskGauge';
import VideoFeed from '../components/VideoFeed';
import { api, getToken } from '../services/api';
import {
  getAudioStatus,
  playTestSound,
  resetAudioState,
  stopAlertSound,
  subscribeAudioStatus,
  unlockAudio,
} from '../services/audioAlerts';
import { MonitorSocket } from '../services/monitorSocket';

const SEVERITY_RANK = { warning: 1, high: 2, critical: 3 };
const CATEGORY_RANK = { alcohol_risk: 1, drowsiness: 2, cardiac_distress: 3 };

function pickHighestPriorityIncident(incidents) {
  return [...incidents].sort((a, b) => {
    const sevDiff = (SEVERITY_RANK[b.severity] || 0) - (SEVERITY_RANK[a.severity] || 0);
    if (sevDiff !== 0) return sevDiff;
    return (CATEGORY_RANK[b.category] || 0) - (CATEGORY_RANK[a.category] || 0);
  })[0];
}

export default function Monitor() {
  const [isMonitoring, setIsMonitoring] = useState(false);
  const [isStarting, setIsStarting] = useState(false);
  const [sessionId, setSessionId] = useState(null);
  const [wsState, setWsState] = useState('disconnected');
  const [runtimeStatus, setRuntimeStatus] = useState(null);
  const [statusError, setStatusError] = useState('');
  const [telemetry, setTelemetry] = useState(null);
  const [riskHistory, setRiskHistory] = useState([]);
  const [activeAlert, setActiveAlert] = useState(null);
  const [recentSessionAlerts, setRecentSessionAlerts] = useState([]);
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [audioReady, setAudioReady] = useState(() => getAudioStatus().ready);
  const [audioBlocked, setAudioBlocked] = useState(false);
  const [audioNotice, setAudioNotice] = useState('');
  const [audioTestStatus, setAudioTestStatus] = useState('');
  const [cameraError, setCameraError] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  // Driver profile drawer
  const [profile, setProfile] = useState(null);
  const [profileSaving, setProfileSaving] = useState(false);
  const [profileSavedMsg, setProfileSavedMsg] = useState('');

  const socketRef = useRef(null);
  const activeSessionRef = useRef(null);
  const startingRef = useRef(false);
  const normalFramesRef = useRef(0);

  const loadRuntimeStatus = useCallback(async () => {
    setStatusError('');
    try {
      const status = await api.monitorStatus();
      setRuntimeStatus(status);
    } catch (err) {
      console.error('[Monitor] Failed to fetch /api/monitor/status:', err);
      setStatusError(err.message || 'Unable to reach backend detection engine status.');
    }
  }, []);

  useEffect(() => {
    loadRuntimeStatus();
    api.getProfile().then(setProfile).catch((err) => {
      console.error('[Monitor] Failed to fetch driver profile:', err);
      if (String(err?.message || '').toLowerCase().includes('session expired')) {
        setErrorMsg(err.message);
      }
    });
    const unsubscribeAudio = subscribeAudioStatus((status) => {
      setAudioReady(status.ready);
      if (status.ready) {
        setAudioBlocked(false);
      } else if (status.blocked) {
        setAudioBlocked(true);
      }
    });
    return () => {
      unsubscribeAudio();
      stopAlertSound();
      socketRef.current?.disconnect();
      socketRef.current = null;
    };
  }, [loadRuntimeStatus]);

  const handleAudioBlocked = useCallback((blocked) => {
    setAudioBlocked(blocked);
    if (blocked) {
      setAudioReady(false);
      setAudioNotice('Browser blocked warning audio. Click Enable Audio to allow alarm sounds.');
    } else {
      setAudioReady(getAudioStatus().ready);
      setAudioNotice('');
    }
  }, []);

  const handleEnableAudio = useCallback(async () => {
    const res = await unlockAudio();
    setAudioReady(res.ready);
    setAudioBlocked(res.blocked);
    setAudioNotice(res.blocked ? res.message : '');
    return res;
  }, []);

  const handleTestAudio = useCallback(async () => {
    setAudioEnabled(true);
    const res = await playTestSound();
    setAudioReady(res.ready);
    setAudioBlocked(res.blocked);
    if (res.played) {
      setAudioNotice('');
      setAudioTestStatus('Test chime played');
      setTimeout(() => setAudioTestStatus(''), 3000);
    } else {
      setAudioTestStatus('');
      setAudioNotice(res.message || 'Browser blocked test sound playback.');
    }
  }, []);

  const handleToggleAudio = useCallback(() => {
    if (audioEnabled && audioReady) {
      // Truly active -> mute
      setAudioEnabled(false);
      stopAlertSound();
      setAudioBlocked(false);
      setAudioNotice('');
      setAudioTestStatus('');
      return;
    }
    // Either muted OR enabled-but-not-yet-unlocked -> unlock AND play audible test chime
    setAudioEnabled(true);
    playTestSound().then((res) => {
      setAudioReady(res.ready);
      setAudioBlocked(res.blocked);
      if (res.played) {
        setAudioNotice('');
        setAudioTestStatus('Sound verified');
        setTimeout(() => setAudioTestStatus(''), 2500);
      } else {
        setAudioTestStatus('');
        setAudioNotice(res.message || 'Browser blocked warning audio playback.');
      }
    });
  }, [audioEnabled, audioReady]);

  const cleanupMonitoring = useCallback(async (sid) => {
    resetAudioState();
    normalFramesRef.current = 0;
    socketRef.current?.disconnect();
    socketRef.current = null;
    setIsMonitoring(false);
    setWsState('disconnected');
    const idToEnd = sid ?? activeSessionRef.current;
    activeSessionRef.current = null;
    setSessionId(null);
    if (idToEnd) {
      try {
        await api.endSession(idToEnd);
      } catch (err) {
        console.warn('[Monitor] Could not end session cleanly:', err?.message);
      }
    }
  }, []);

  const handleStart = async () => {
    if (startingRef.current || isMonitoring) return;
    startingRef.current = true;
    setIsStarting(true);
    setErrorMsg('');
    setCameraError('');
    setStatusError('');

    // Unlock Web Audio synchronously within the Start Monitoring user gesture
    // BEFORE any await so browsers allow subsequent alert sounds over WebSocket.
    if (audioEnabled) {
      unlockAudio().then((res) => {
        setAudioReady(res.ready);
        setAudioBlocked(res.blocked);
        setAudioNotice(res.blocked ? res.message : '');
      });
    }

    const token = getToken();
    if (!token) {
      setErrorMsg('Session expired. Please sign out and sign in again before starting monitoring.');
      startingRef.current = false;
      setIsStarting(false);
      return;
    }

    let createdSessionId = null;
    try {
      console.info('[Monitor] Starting monitoring session...');
      const sess = await api.startSession('Primary Webcam');
      if (!sess?.id) {
        throw new Error('Backend did not return a valid monitoring session ID.');
      }
      createdSessionId = sess.id;
      activeSessionRef.current = sess.id;
      setSessionId(sess.id);
      setRiskHistory([]);
      setRecentSessionAlerts([]);
      setActiveAlert(null);
      setTelemetry(null);
      setWsState('connecting');
      console.info('[Monitor] Created session #' + sess.id + ', opening WebSocket...');

      // Ensure no stale socket remains open
      socketRef.current?.disconnect();

      const socket = new MonitorSocket({
        token,
        sessionId: sess.id,
        onOpen: () => {
          setWsState('connected');
          setErrorMsg('');
        },
        onReconnecting: (attempt, max) => {
          setWsState('connecting');
          setErrorMsg(`WebSocket disconnected. Reconnecting (${attempt}/${max})...`);
        },
        onClose: (event) => {
          if (event?.unexpected) {
            setWsState('error');
            if (event.code === 4401) {
              setErrorMsg('WebSocket authentication failed (expired token). Please sign in again.');
            } else if (!event.hadError) {
              setErrorMsg(`WebSocket closed unexpectedly (code ${event.code}). Check backend status and retry.`);
            }
          } else {
            setWsState('disconnected');
          }
        },
        onError: () => {
          setWsState('error');
          setErrorMsg(
            'WebSocket connection failed. Verify the backend server is awake and reachable via HTTPS/WSS.'
          );
        },
        onMessage: (msg) => {
          if (msg.type === 'ready') {
            console.info('[Monitor] Backend engines ready:', msg.engines);
            setRuntimeStatus((prev) => ({ ...(prev || {}), engines: msg.engines }));
            return;
          }
          if (msg.type === 'error') {
            console.error('[Monitor] Backend frame error:', msg.detail);
            setErrorMsg(msg.detail || 'Frame analysis error.');
            return;
          }
          if (msg.type === 'telemetry') {
            setTelemetry(msg);
            const label = new Date(msg.timestamp * 1000).toLocaleTimeString([], {
              minute: '2-digit',
              second: '2-digit',
            });
            setRiskHistory((prev) => [
              ...prev.slice(-39),
              {
                label,
                overall: Math.round(msg.risk?.overall_score ?? 0),
                drowsiness: Math.round(msg.drowsiness?.score ?? 0),
                alcohol: Math.round(msg.alcohol?.score ?? 0),
                distress: Math.round(msg.distress?.score ?? 0),
              },
            ]);
            const incomingIncidents = Array.isArray(msg.saved_incidents) && msg.saved_incidents.length > 0
              ? msg.saved_incidents
              : Array.isArray(msg.risk?.triggered_alerts) && msg.risk.triggered_alerts.length > 0
              ? msg.risk.triggered_alerts.map((tr) => ({ ...tr, timestamp: msg.timestamp }))
              : [];

            if (incomingIncidents.length > 0) {
              normalFramesRef.current = 0;
              const priorityAlert = pickHighestPriorityIncident(incomingIncidents);
              setActiveAlert(priorityAlert);
              if (Array.isArray(msg.saved_incidents) && msg.saved_incidents.length > 0) {
                setRecentSessionAlerts((prev) => [...[...msg.saved_incidents].reverse(), ...prev].slice(0, 8));
              }
            } else if (msg.risk?.level === 'normal') {
              // Auto-stop repeating emergency sound once driver genuinely recovers to normal
              normalFramesRef.current += 1;
              if (normalFramesRef.current >= 5) {
                stopAlertSound();
              }
            } else {
              normalFramesRef.current = 0;
            }
          }
        },
      });
      socketRef.current = socket;
      socket.connect();
      setIsMonitoring(true);
    } catch (err) {
      console.error('[Monitor] Failed to start monitoring:', err);
      setErrorMsg(err.message || 'Could not start monitoring session.');
      await cleanupMonitoring(createdSessionId);
    } finally {
      startingRef.current = false;
      setIsStarting(false);
    }
  };

  const handleStop = async () => {
    console.info('[Monitor] Stopping monitoring session...');
    await cleanupMonitoring(activeSessionRef.current);
  };

  const handleCameraError = useCallback((msg) => {
    setCameraError(msg);
    if (msg && activeSessionRef.current) {
      resetAudioState();
      setErrorMsg(msg);
      // Release session & socket cleanly if webcam fails after startup
      socketRef.current?.disconnect();
      socketRef.current = null;
      setWsState('disconnected');
      const sid = activeSessionRef.current;
      activeSessionRef.current = null;
      setSessionId(null);
      setIsMonitoring(false);
      api.endSession(sid).catch(() => {});
    }
  }, []);

  const handleReset = () => {
    resetAudioState();
    normalFramesRef.current = 0;
    socketRef.current?.sendReset();
    setRiskHistory([]);
    setActiveAlert(null);
  };

  const canCaptureFrame = useCallback(() => Boolean(socketRef.current?.isReady()), []);

  const handleFrameCapture = useCallback((dataUrl) => {
    if (socketRef.current?.isReady()) {
      socketRef.current.sendFrame(dataUrl);
    }
  }, []);

  const handleProfileSave = async (e) => {
    e.preventDefault();
    if (!profile) return;
    setProfileSaving(true);
    setProfileSavedMsg('');
    try {
      const updated = await api.updateProfile({
        full_name: profile.full_name,
        vehicle_plate: profile.vehicle_plate,
        vehicle_model: profile.vehicle_model,
        emergency_contact_name: profile.emergency_contact_name,
        emergency_contact_email: profile.emergency_contact_email,
        emergency_contact_phone: profile.emergency_contact_phone,
      });
      setProfile(updated);
      setProfileSavedMsg('Emergency contact saved.');
    } catch (err) {
      setProfileSavedMsg(err.message || 'Failed to save profile.');
    } finally {
      setProfileSaving(false);
    }
  };

  const drowsy = telemetry?.drowsiness;
  const alcohol = telemetry?.alcohol;
  const distress = telemetry?.distress;
  const engines = telemetry?.engines || runtimeStatus?.engines || {
    drowsiness: runtimeStatus?.drowsiness_engine,
    alcohol: runtimeStatus?.yolo_status,
    distress: runtimeStatus?.distress_engine,
  };

  return (
    <div className="mx-auto max-w-7xl space-y-5 px-4 py-6 sm:px-6">
      {/* Control Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-bold text-white">Live Driver Monitoring</h2>
          <p className="text-xs text-slate-400">
            Session: {sessionId ? `#${sessionId}` : 'None'} · WebSocket:{' '}
            <span
              className={
                wsState === 'connected'
                  ? 'text-emerald-400'
                  : wsState === 'error'
                  ? 'text-rose-400'
                  : 'text-slate-400'
              }
            >
              {wsState}
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleToggleAudio}
            className="btn-secondary"
            title={
              !audioEnabled
                ? 'Enable warning audio'
                : audioReady
                ? 'Audio active — click to mute'
                : 'Click to activate warning audio in this browser'
            }
          >
            {!audioEnabled ? (
              <>
                <VolumeX className="h-4 w-4 text-slate-400" />
                <span>Muted</span>
              </>
            ) : audioReady ? (
              <>
                <Volume2 className="h-4 w-4 text-emerald-400" />
                <span>Audio On</span>
              </>
            ) : (
              <>
                <Volume2 className="h-4 w-4 text-amber-400" />
                <span>{audioBlocked ? 'Audio Blocked' : 'Enable Audio'}</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={handleTestAudio}
            className="btn-secondary"
            title="Play a test chime to verify speaker output"
          >
            <span>{audioTestStatus || 'Test Sound'}</span>
          </button>

          {isMonitoring && (
            <button type="button" onClick={handleReset} className="btn-secondary">
              <RotateCcw className="h-4 w-4" />
              <span>Reset State</span>
            </button>
          )}

          {!isMonitoring ? (
            <button type="button" onClick={handleStart} disabled={isStarting} className="btn-primary">
              <Play className="h-4 w-4" />
              <span>{isStarting ? 'Starting...' : 'Start Monitoring'}</span>
            </button>
          ) : (
            <button type="button" onClick={handleStop} className="btn-danger">
              <Square className="h-4 w-4" />
              <span>Stop Session</span>
            </button>
          )}
        </div>
      </div>

      {(errorMsg || statusError) && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-950/50 px-4 py-2.5 text-sm text-rose-200">
          <span>{errorMsg || statusError}</span>
          {statusError && !runtimeStatus && (
            <button type="button" onClick={loadRuntimeStatus} className="btn-secondary !px-3 !py-1 text-xs">
              Retry Status
            </button>
          )}
        </div>
      )}

      {audioEnabled && audioBlocked && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/40 bg-amber-950/50 px-4 py-2.5 text-sm text-amber-200">
          <span>{audioNotice || 'Browser blocked warning audio playback.'}</span>
          <button type="button" onClick={handleEnableAudio} className="btn-secondary !px-3 !py-1 text-xs">
            Enable Audio
          </button>
        </div>
      )}

      {/* Active alert banner */}
      <AlertBanner
        alert={activeAlert}
        audioEnabled={audioEnabled}
        audioBlocked={audioBlocked}
        onToggleAudio={handleToggleAudio}
        onEnableAudio={handleTestAudio}
        onAudioBlocked={handleAudioBlocked}
        onDismiss={() => setActiveAlert(null)}
      />

      {/* Engine Readiness Bar */}
      <div className="grid gap-3 sm:grid-cols-3">
        <div className="card flex items-center gap-3 p-3.5 text-xs">
          <Cpu className="h-4 w-4 shrink-0 text-sky-400" />
          <div>
            <p className="font-semibold text-slate-200">Drowsiness Engine</p>
            <p className="text-slate-400">{engines.drowsiness || 'loading...'}</p>
          </div>
        </div>
        <div className="card flex items-center gap-3 p-3.5 text-xs">
          <Wine className="h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <p className="font-semibold text-slate-200">Alcohol / YOLO Engine</p>
            <p className="text-slate-400">{engines.yolo_status || engines.alcohol || 'loading...'}</p>
          </div>
        </div>
        <div className="card flex items-center gap-3 p-3.5 text-xs">
          <HeartPulse className="h-4 w-4 shrink-0 text-rose-400" />
          <div>
            <p className="font-semibold text-slate-200">Distress Engine</p>
            <p className="text-slate-400">{engines.distress || 'loading...'}</p>
          </div>
        </div>
      </div>

      {/* Main Grid */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Live Video Feed + Risk Timeline */}
        <div className="space-y-5 lg:col-span-7">
          <VideoFeed
            isMonitoring={isMonitoring}
            telemetry={telemetry}
            canCapture={canCaptureFrame}
            onFrameCapture={handleFrameCapture}
            cameraError={cameraError}
            onCameraError={handleCameraError}
          />

          <div className="card p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Activity className="h-4 w-4 text-sky-400" />
                Real-Time Risk Score Timeline
              </h3>
              <span className="text-[11px] text-slate-400">Last 40 samples</span>
            </div>
            <RiskTimelineChart history={riskHistory} />
          </div>
        </div>

        {/* Right: Risk Gauge + Detailed Metrics + Explainability */}
        <div className="space-y-5 lg:col-span-5">
          <RiskGauge
            risk={telemetry?.risk}
            drowsiness={drowsy}
            alcohol={alcohol}
            distress={distress}
          />

          {/* Detailed Biometrics */}
          <div className="card p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">Live Vision Metrics</h3>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <MetricTile
                label="EAR (Left / Right)"
                value={
                  drowsy?.ear != null
                    ? `${drowsy.ear.toFixed(3)} (${drowsy.left_ear?.toFixed(2)}/${drowsy.right_ear?.toFixed(2)})`
                    : 'N/A (CV fallback)'
                }
              />
              <MetricTile
                label="MAR (Mouth)"
                value={drowsy?.mar != null ? drowsy.mar.toFixed(3) : '—'}
              />
              <MetricTile
                label="Blink Rate / Count"
                value={drowsy ? `${drowsy.blink_rate_per_min}/min (${drowsy.blink_count})` : '—'}
              />
              <MetricTile
                label="PERCLOS"
                value={drowsy ? `${Math.round(drowsy.perclos * 100)}%` : '—'}
              />
              <MetricTile
                label="Head Pose (P/Y/R)"
                value={
                  drowsy?.head_pitch != null
                    ? `${drowsy.head_pitch}° / ${drowsy.head_yaw}° / ${drowsy.head_roll ?? 0}°`
                    : '—'
                }
              />
              <MetricTile
                label="Motion Energy"
                value={distress ? distress.motion_energy.toFixed(2) : '—'}
              />
              <MetricTile
                label="Containers (YOLO)"
                value={alcohol ? `${alcohol.containers_detected?.length ?? 0} detected` : '—'}
              />
              <MetricTile
                label="Yaw Sway (σ)"
                value={alcohol ? `${alcohol.yaw_std_deg}°` : '—'}
              />
            </div>
          </div>

          {/* Explainable Detection Panel */}
          <div className="card p-5">
            <h3 className="mb-2.5 flex items-center gap-2 text-sm font-semibold text-white">
              <AlertTriangle className="h-4 w-4 text-amber-400" />
              Explainable Detection Cues
            </h3>
            {telemetry?.risk?.reasons?.length ? (
              <ul className="space-y-1.5 text-xs text-slate-300">
                {telemetry.risk.reasons.map((r, idx) => (
                  <li key={idx} className="rounded-lg border border-slate-800 bg-cockpit-950/70 px-3 py-1.5">
                    {r}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-slate-500">
                No abnormal indicators detected in the current frame window.
              </p>
            )}

            <div className="mt-4 space-y-2 border-t border-slate-800 pt-3 text-[11px] text-slate-400">
              <p>
                <strong className="text-amber-300">Alcohol Notice:</strong> Visual cues indicate
                possible impairment risk only; camera cannot measure BAC or confirm intake.
              </p>
              <p>
                <strong className="text-rose-300">Medical Notice:</strong> Camera cannot diagnose a
                heart attack; alerts indicate unusual posture or unresponsiveness requiring medical assessment.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Row: Session Alerts + Emergency Contact Profile */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Recent Session Incidents</h3>
          {recentSessionAlerts.length === 0 ? (
            <p className="text-xs text-slate-500">No incidents triggered during this session.</p>
          ) : (
            <div className="space-y-2">
              {recentSessionAlerts.map((inc) => (
                <div
                  key={inc.id}
                  className="flex items-start justify-between rounded-xl border border-slate-800 bg-cockpit-950/70 p-3 text-xs"
                >
                  <div>
                    <span className="font-semibold uppercase text-amber-300">
                      {inc.severity} · {inc.category.replace(/_/g, ' ')}
                    </span>
                    <p className="mt-0.5 text-slate-200">{inc.summary}</p>
                  </div>
                  <span className="tabular-nums text-slate-400">{Math.round(inc.risk_score)}/100</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <form onSubmit={handleProfileSave} className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Emergency Contact &amp; Vehicle Profile</h3>
          {profile ? (
            <div className="grid gap-3 sm:grid-cols-2">
              <input
                className="input-field"
                placeholder="Vehicle Plate"
                value={profile.vehicle_plate || ''}
                onChange={(e) => setProfile({ ...profile, vehicle_plate: e.target.value })}
              />
              <input
                className="input-field"
                placeholder="Vehicle Model"
                value={profile.vehicle_model || ''}
                onChange={(e) => setProfile({ ...profile, vehicle_model: e.target.value })}
              />
              <input
                className="input-field"
                placeholder="Emergency Contact Name"
                value={profile.emergency_contact_name || ''}
                onChange={(e) => setProfile({ ...profile, emergency_contact_name: e.target.value })}
              />
              <input
                type="email"
                className="input-field"
                placeholder="Emergency Contact Email"
                value={profile.emergency_contact_email || ''}
                onChange={(e) => setProfile({ ...profile, emergency_contact_email: e.target.value })}
              />
              <div className="flex items-center justify-between sm:col-span-2">
                <span className="text-xs text-slate-400">{profileSavedMsg}</span>
                <button type="submit" disabled={profileSaving} className="btn-secondary">
                  <Save className="h-4 w-4" />
                  <span>{profileSaving ? 'Saving...' : 'Save Profile'}</span>
                </button>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">Loading profile...</p>
          )}
        </form>
      </div>
    </div>
  );
}

function MetricTile({ label, value }) {
  return (
    <div className="rounded-xl border border-slate-800/80 bg-cockpit-950/70 p-2.5">
      <p className="text-[11px] text-slate-400">{label}</p>
      <p className="mt-0.5 font-semibold tabular-nums text-slate-100">{value}</p>
    </div>
  );
}
