import React, { useEffect, useRef } from 'react';
import { AlertOctagon, AlertTriangle, Info, Volume2, VolumeX, X } from 'lucide-react';
import { playAlertSound, stopAlertSound } from '../services/audioAlerts';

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

export default function AlertBanner({
  alert,
  audioEnabled,
  audioBlocked,
  onToggleAudio,
  onEnableAudio,
  onAudioBlocked,
  onDismiss,
}) {
  const onAudioBlockedRef = useRef(onAudioBlocked);
  onAudioBlockedRef.current = onAudioBlocked;

  const lastHandledKeyRef = useRef(null);

  useEffect(() => {
    if (!audioEnabled) {
      stopAlertSound();
      return;
    }
    if (!alert) {
      stopAlertSound();
      lastHandledKeyRef.current = null;
      return;
    }

    const key =
      alert.id !== undefined && alert.id !== null
        ? `id:${alert.id}`
        : `${alert.category || 'general'}:${alert.severity || 'warning'}:${alert.detected_at || alert.timestamp || ''}`;

    if (lastHandledKeyRef.current === key) return;
    lastHandledKeyRef.current = key;

    let cancelled = false;
    playAlertSound(alert)
      .then((result) => {
        if (cancelled) return;
        if (result.blocked) {
          onAudioBlockedRef.current?.(true);
        } else if (result.played) {
          onAudioBlockedRef.current?.(false);
        }
      })
      .catch((err) => {
        console.error('[AlertBanner] Unexpected audio playback error:', err);
        if (!cancelled) onAudioBlockedRef.current?.(true);
      });

    return () => {
      cancelled = true;
    };
  }, [alert, audioEnabled]);

  useEffect(() => {
    return () => {
      stopAlertSound();
    };
  }, []);

  if (!alert) return null;

  const style = STYLES[alert.severity] || STYLES.warning;
  const Icon = style.Icon;

  const handleDismiss = () => {
    stopAlertSound();
    lastHandledKeyRef.current = null;
    onDismiss?.();
  };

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
          {audioEnabled && audioBlocked && (
            <div className="pt-1 text-xs">
              <span className="opacity-90">
                Browser blocked warning sound playback.{' '}
              </span>
              <button
                type="button"
                onClick={onEnableAudio}
                className="font-semibold underline underline-offset-2 hover:opacity-100"
              >
                Click here to enable warning sound
              </button>
            </div>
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
          onClick={handleDismiss}
          className="rounded-lg border border-white/20 bg-white/10 p-2 text-xs hover:bg-white/20"
          title="Dismiss alert banner"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
