import React, { useEffect, useRef } from 'react';
import { AlertOctagon, AlertTriangle, Info, Volume2, VolumeX, X } from 'lucide-react';

function playTone(severity) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);

    if (severity === 'critical') {
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(880, ctx.currentTime);
      osc.frequency.setValueAtTime(660, ctx.currentTime + 0.16);
      osc.frequency.setValueAtTime(880, ctx.currentTime + 0.32);
      gain.gain.setValueAtTime(0.14, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.55);
      osc.start();
      osc.stop(ctx.currentTime + 0.55);
    } else if (severity === 'high') {
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(720, ctx.currentTime);
      osc.frequency.setValueAtTime(540, ctx.currentTime + 0.18);
      gain.gain.setValueAtTime(0.12, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.42);
      osc.start();
      osc.stop(ctx.currentTime + 0.42);
    } else {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(520, ctx.currentTime);
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
      osc.start();
      osc.stop(ctx.currentTime + 0.25);
    }

    setTimeout(() => {
      ctx.close().catch(() => {});
    }, 700);
  } catch {
    // Ignore autoplay blocks until user interacts
  }
}

const STYLES = {
  critical: {
    wrap: 'border-rose-500/70 bg-rose-950/70 text-rose-100',
    badge: 'bg-rose-500 text-white',
    Icon: AlertOctagon,
    label: 'CRITICAL EMERGENCY ALERT',
  },
  high: {
    wrap: 'border-amber-500/70 bg-amber-950/60 text-amber-100',
    badge: 'bg-amber-500 text-slate-950',
    Icon: AlertTriangle,
    label: 'HIGH-PRIORITY WARNING',
  },
  warning: {
    wrap: 'border-yellow-500/50 bg-yellow-950/40 text-yellow-100',
    badge: 'bg-yellow-400 text-slate-950',
    Icon: Info,
    label: 'SAFETY CAUTION',
  },
};

export default function AlertBanner({ alert, audioEnabled, onToggleAudio, onDismiss }) {
  const lastPlayedRef = useRef(null);

  useEffect(() => {
    if (!alert || !audioEnabled) return;
    const key = `${alert.id || alert.category}-${alert.severity}-${alert.detected_at || alert.timestamp}`;
    if (lastPlayedRef.current === key) return;
    lastPlayedRef.current = key;
    playTone(alert.severity);
  }, [alert, audioEnabled]);

  if (!alert) return null;

  const style = STYLES[alert.severity] || STYLES.warning;
  const Icon = style.Icon;

  return (
    <div
      role="alert"
      className={`card flex flex-col gap-3 border p-4 transition sm:flex-row sm:items-start sm:justify-between ${style.wrap}`}
    >
      <div className="flex items-start gap-3">
        <div className={`mt-0.5 rounded-xl p-2 ${style.badge}`}>
          <Icon className="h-5 w-5" />
        </div>
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className={`rounded-full px-2 py-0.5 text-[11px] font-bold tracking-wide ${style.badge}`}>
              {style.label}
            </span>
            <span className="text-xs font-medium uppercase tracking-wider opacity-80">
              {String(alert.category || '').replace(/_/g, ' ')}
            </span>
            {alert.risk_score !== undefined && (
              <span className="text-xs opacity-80">Score: {Math.round(alert.risk_score)}/100</span>
            )}
          </div>
          <p className="text-sm font-semibold">{alert.summary}</p>
          {alert.disclaimer && (
            <p className="text-xs opacity-85">{alert.disclaimer}</p>
          )}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        <button
          type="button"
          onClick={onToggleAudio}
          className="rounded-lg border border-white/20 bg-white/10 p-2 text-xs hover:bg-white/20"
          title={audioEnabled ? 'Mute alarm sound' : 'Enable alarm sound'}
        >
          {audioEnabled ? <Volume2 className="h-4 w-4" /> : <VolumeX className="h-4 w-4" />}
        </button>
        <button
          type="button"
          onClick={onDismiss}
          className="rounded-lg border border-white/20 bg-white/10 p-2 text-xs hover:bg-white/20"
          title="Dismiss alert banner"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
