/**
 * Singleton Web Audio alert manager for DriverGuard AI.
 *
 * Key guarantees:
 * - Reuses ONE AudioContext unlocked synchronously inside a direct user click gesture.
 * - Reports honest status (uninitialized / suspended / running / unsupported) so UI never
 *   falsely displays "Audio On" before the browser allows playback.
 * - Sustains audible envelopes routed through a master gain node (clear on laptop speakers).
 * - Repeats critical alarms at a controlled interval while active; stops immediately on
 *   dismiss, mute, Stop Session, Reset State, recovery, or unmount.
 * - Enforces per-category cooldowns, event deduplication, and non-overlapping preemption
 *   when a higher-severity alert arrives.
 * - Logs errors/blocks to console instead of silently swallowing them.
 */

const COOLDOWN_MS = {
  warning: 4500,
  high: 3500,
  critical: 2200,
};

const REPEAT_INTERVAL_MS = {
  critical: 2200,
  high: 4000,
  warning: 0, // Single clear notification chime for normal warnings
};

const SEVERITY_RANK = {
  warning: 1,
  high: 2,
  critical: 3,
};

const MASTER_GAIN_LEVEL = 0.85;

// Sustained note envelopes (sustain at full `volume` for most of duration so tones are clearly audible)
const PATTERNS = {
  // Critical emergency alarm (any critical alert — loud, urgent, repeating)
  critical_emergency: [
    { freq: 960, type: 'square', duration: 0.16, offset: 0.0, volume: 0.34 },
    { freq: 720, type: 'square', duration: 0.16, offset: 0.20, volume: 0.34 },
    { freq: 960, type: 'square', duration: 0.16, offset: 0.40, volume: 0.38 },
    { freq: 720, type: 'square', duration: 0.26, offset: 0.60, volume: 0.38 },
  ],
  // Critical drowsiness alarm (distinct sawtooth 3-pulse)
  drowsiness_critical: [
    { freq: 880, type: 'sawtooth', duration: 0.20, offset: 0.0, volume: 0.36 },
    { freq: 660, type: 'sawtooth', duration: 0.20, offset: 0.25, volume: 0.36 },
    { freq: 920, type: 'sawtooth', duration: 0.30, offset: 0.50, volume: 0.40 },
  ],
  // High-priority warning (drowsiness / alcohol / distress high)
  high_warning: [
    { freq: 820, type: 'triangle', duration: 0.18, offset: 0.0, volume: 0.38 },
    { freq: 620, type: 'triangle', duration: 0.18, offset: 0.23, volume: 0.38 },
    { freq: 820, type: 'triangle', duration: 0.22, offset: 0.46, volume: 0.40 },
  ],
  // Drowsiness caution (short ascending notification)
  drowsiness_warning: [
    { freq: 580, type: 'sine', duration: 0.16, offset: 0.0, volume: 0.30 },
    { freq: 720, type: 'sine', duration: 0.20, offset: 0.21, volume: 0.32 },
  ],
  // Alcohol-risk caution (lower two-tone chime)
  alcohol_risk_warning: [
    { freq: 480, type: 'triangle', duration: 0.18, offset: 0.0, volume: 0.34 },
    { freq: 390, type: 'triangle', duration: 0.22, offset: 0.24, volume: 0.34 },
  ],
  // Audible confirmation tone for "Test Sound" / enabling audio
  test_tone: [
    { freq: 660, type: 'sine', duration: 0.15, offset: 0.0, volume: 0.32 },
    { freq: 880, type: 'sine', duration: 0.22, offset: 0.19, volume: 0.34 },
  ],
  default_warning: [
    { freq: 560, type: 'sine', duration: 0.22, offset: 0.0, volume: 0.30 },
  ],
};

let sharedCtx = null;
let masterGainNode = null;
let activeNodes = [];
let endTimer = null;
let repeatTimer = null;
let activeAlertSeverity = null;
let activeAlertCategory = null;
let lastPlayedByCategory = new Map();
let playedEventKeys = new Set();
const statusListeners = new Set();

function getAudioContextClass() {
  if (typeof window === 'undefined') return null;
  return window.AudioContext || window.webkitAudioContext || null;
}

function emitStatus() {
  const status = getAudioStatus();
  for (const fn of statusListeners) {
    try {
      fn(status);
    } catch {
      // Ignore subscriber errors
    }
  }
}

export function subscribeAudioStatus(listener) {
  statusListeners.add(listener);
  return () => {
    statusListeners.delete(listener);
  };
}

function getOrCreateContext() {
  const AudioCtx = getAudioContextClass();
  if (!AudioCtx) return null;
  if (!sharedCtx || sharedCtx.state === 'closed') {
    sharedCtx = new AudioCtx();
    masterGainNode = sharedCtx.createGain();
    masterGainNode.gain.setValueAtTime(MASTER_GAIN_LEVEL, sharedCtx.currentTime);
    masterGainNode.connect(sharedCtx.destination);
    if (typeof sharedCtx.addEventListener === 'function') {
      sharedCtx.addEventListener('statechange', () => {
        console.info('[AudioAlerts] AudioContext state changed:', sharedCtx?.state);
        emitStatus();
      });
    } else {
      sharedCtx.onstatechange = () => {
        console.info('[AudioAlerts] AudioContext state changed:', sharedCtx?.state);
        emitStatus();
      };
    }
  }
  return sharedCtx;
}

export function getAudioStatus() {
  if (!getAudioContextClass()) {
    return { supported: false, state: 'unsupported', ready: false, blocked: true };
  }
  const state = sharedCtx ? sharedCtx.state : 'uninitialized';
  return {
    supported: true,
    state,
    ready: state === 'running',
    blocked: state === 'suspended' || state === 'interrupted',
  };
}

function buildEventKey(alert) {
  if (!alert) return '';
  if (alert.id !== undefined && alert.id !== null) {
    return `id:${alert.id}`;
  }
  return `${alert.category || 'general'}:${alert.severity || 'warning'}:${alert.detected_at || alert.timestamp || ''}`;
}

function selectPattern(category, severity) {
  const cat = String(category || '').toLowerCase();
  const sev = String(severity || 'warning').toLowerCase();
  if (cat === 'cardiac_distress') {
    return sev === 'warning' ? PATTERNS.high_warning : PATTERNS.critical_emergency;
  }
  if (cat === 'drowsiness') {
    if (sev === 'critical') return PATTERNS.drowsiness_critical;
    if (sev === 'high') return PATTERNS.high_warning;
    return PATTERNS.drowsiness_warning;
  }
  if (cat === 'alcohol_risk') {
    if (sev === 'critical') return PATTERNS.critical_emergency;
    if (sev === 'high') return PATTERNS.high_warning;
    return PATTERNS.alcohol_risk_warning;
  }
  if (sev === 'critical') return PATTERNS.critical_emergency;
  if (sev === 'high') return PATTERNS.high_warning;
  return PATTERNS.default_warning;
}

function stopActiveNodesOnly() {
  if (endTimer !== null) {
    clearTimeout(endTimer);
    endTimer = null;
  }
  const nodes = activeNodes;
  activeNodes = [];
  for (const { osc, gain } of nodes) {
    try {
      osc.onended = null;
      osc.stop();
    } catch {
      // Oscillator may already have ended
    }
    try {
      osc.disconnect();
      gain.disconnect();
    } catch {
      // Ignore disconnect errors
    }
  }
}

export function stopAlertSound() {
  if (repeatTimer !== null) {
    clearTimeout(repeatTimer);
    repeatTimer = null;
  }
  activeAlertSeverity = null;
  activeAlertCategory = null;
  stopActiveNodesOnly();
}

export function resetAudioState() {
  stopAlertSound();
  lastPlayedByCategory.clear();
  playedEventKeys.clear();
}

export function resetAudioCooldowns() {
  lastPlayedByCategory.clear();
  playedEventKeys.clear();
}

function scheduleNotes(ctx, notes) {
  const destination = masterGainNode || ctx.destination;
  const startBase = ctx.currentTime + 0.015;
  let maxEnd = 0;

  for (const note of notes) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = note.type;
    osc.frequency.setValueAtTime(note.freq, startBase + note.offset);

    const t0 = startBase + note.offset;
    const t1 = t0 + note.duration;
    const attackEnd = Math.min(t1 - 0.01, t0 + 0.015);
    const releaseStart = Math.max(attackEnd, t1 - 0.03);

    // Attack -> sustained loud level -> smooth release (no clicks, clearly audible)
    gain.gain.setValueAtTime(0.0001, t0);
    gain.gain.linearRampToValueAtTime(note.volume, attackEnd);
    gain.gain.setValueAtTime(note.volume, releaseStart);
    gain.gain.exponentialRampToValueAtTime(0.0001, t1);

    osc.connect(gain);
    gain.connect(destination);
    osc.start(t0);
    osc.stop(t1 + 0.02);

    activeNodes.push({ osc, gain });
    maxEnd = Math.max(maxEnd, note.offset + note.duration + 0.05);
  }

  endTimer = setTimeout(() => {
    stopActiveNodesOnly();
  }, Math.ceil(maxEnd * 1000) + 80);

  return maxEnd;
}

/**
 * Create/resume the shared AudioContext inside a direct user click handler
 * so browser autoplay policies allow subsequent WebSocket alert playback.
 */
export async function unlockAudio() {
  const ctx = getOrCreateContext();
  if (!ctx) {
    const msg = 'Web Audio is not supported in this browser.';
    console.warn('[AudioAlerts]', msg);
    emitStatus();
    return { supported: false, unlocked: false, ready: false, blocked: true, message: msg };
  }

  try {
    if (ctx.state === 'suspended' || ctx.state === 'interrupted') {
      await ctx.resume();
    }
    if (ctx.state === 'running') {
      // Play a tiny silent buffer inside the gesture to fully unlock output on Chrome/Safari/iOS
      const buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      src.start(0);
    }
    const ready = ctx.state === 'running';
    if (!ready) {
      console.warn('[AudioAlerts] AudioContext failed to enter running state:', ctx.state);
    }
    emitStatus();
    return {
      supported: true,
      unlocked: ready,
      ready,
      blocked: !ready,
      message: ready
        ? ''
        : 'Browser blocked alert audio. Click Enable Audio or check browser site sound settings.',
    };
  } catch (err) {
    console.error('[AudioAlerts] Failed to unlock AudioContext:', err);
    emitStatus();
    return {
      supported: true,
      unlocked: false,
      ready: false,
      blocked: true,
      message: 'Browser blocked alert audio. Click Enable Audio or check browser site sound settings.',
    };
  }
}

/**
 * Play an unmistakable test chime (and unlock AudioContext if needed) so the user
 * can immediately verify speakers work before monitoring.
 */
export async function playTestSound() {
  const unlockRes = await unlockAudio();
  if (!unlockRes.unlocked || !sharedCtx || sharedCtx.state !== 'running') {
    console.warn('[AudioAlerts] Test sound blocked:', unlockRes.message);
    return { played: false, blocked: true, ready: false, message: unlockRes.message };
  }
  try {
    stopActiveNodesOnly();
    scheduleNotes(sharedCtx, PATTERNS.test_tone);
    console.info('[AudioAlerts] Test sound played successfully.');
    return { played: true, blocked: false, ready: true, message: 'Test sound played.' };
  } catch (err) {
    console.error('[AudioAlerts] Test sound playback error:', err);
    return {
      played: false,
      blocked: true,
      ready: false,
      message: 'Failed to play test sound. Check system volume and browser audio permissions.',
    };
  }
}

function scheduleRepeatIfNeeded(category, severity) {
  if (repeatTimer !== null) {
    clearTimeout(repeatTimer);
    repeatTimer = null;
  }
  const intervalMs = REPEAT_INTERVAL_MS[severity] || 0;
  if (intervalMs <= 0) return;

  repeatTimer = setTimeout(async () => {
    repeatTimer = null;
    if (activeAlertSeverity !== severity || activeAlertCategory !== category) return;
    if (!sharedCtx || sharedCtx.state !== 'running') {
      console.warn('[AudioAlerts] Repeating alarm skipped — AudioContext state:', sharedCtx?.state);
      emitStatus();
      return;
    }
    try {
      stopActiveNodesOnly();
      const notes = selectPattern(category, severity);
      scheduleNotes(sharedCtx, notes);
      lastPlayedByCategory.set(category, Date.now());
      scheduleRepeatIfNeeded(category, severity);
    } catch (err) {
      console.error('[AudioAlerts] Repeating alarm playback error:', err);
    }
  }, intervalMs);
}

/**
 * Play a distinct non-overlapping warning or repeating emergency alarm for an alert event.
 * Returns { played, blocked, reason }.
 */
export async function playAlertSound(alert) {
  if (!alert) return { played: false, blocked: false, reason: 'no_alert' };

  const category = String(alert.category || 'general').toLowerCase();
  const severity = String(alert.severity || 'warning').toLowerCase();
  const eventKey = buildEventKey(alert);

  // Deduplicate exact same event (unless it escalates an already-active alert? Distinct IDs bypass.)
  if (eventKey && playedEventKeys.has(eventKey)) {
    return { played: false, blocked: false, reason: 'duplicate_event' };
  }

  const now = Date.now();
  const cooldown = COOLDOWN_MS[severity] ?? COOLDOWN_MS.warning;
  const lastTs = lastPlayedByCategory.get(category) ?? 0;
  const currentRank = SEVERITY_RANK[activeAlertSeverity] || 0;
  const incomingRank = SEVERITY_RANK[severity] || 1;
  const isEscalation = incomingRank > currentRank;

  if (!isEscalation && now - lastTs < cooldown) {
    return { played: false, blocked: false, reason: 'cooldown' };
  }

  const ctx = getOrCreateContext();
  if (!ctx) {
    console.warn('[AudioAlerts] Web Audio API unsupported.');
    emitStatus();
    return { played: false, blocked: true, reason: 'unsupported' };
  }

  if (ctx.state === 'suspended' || ctx.state === 'interrupted') {
    try {
      await ctx.resume();
    } catch (err) {
      console.warn('[AudioAlerts] Autoplay blocked when attempting resume for alert:', err);
      emitStatus();
      return { played: false, blocked: true, reason: 'autoplay_blocked' };
    }
  }

  if (ctx.state !== 'running') {
    console.warn('[AudioAlerts] Alert sound blocked — AudioContext state:', ctx.state);
    emitStatus();
    return { played: false, blocked: true, reason: 'autoplay_blocked' };
  }

  try {
    // Stop any previous lower/overlapping sound & repeat timer before playing new alert
    stopAlertSound();
    activeAlertSeverity = severity;
    activeAlertCategory = category;
    lastPlayedByCategory.set(category, now);
    if (eventKey) {
      playedEventKeys.add(eventKey);
      // Keep bounded memory
      if (playedEventKeys.size > 200) {
        const oldest = playedEventKeys.values().next().value;
        playedEventKeys.delete(oldest);
      }
    }

    const notes = selectPattern(category, severity);
    scheduleNotes(ctx, notes);
    scheduleRepeatIfNeeded(category, severity);

    console.info('[AudioAlerts] Playing alert sound:', { category, severity, repeating: (REPEAT_INTERVAL_MS[severity] || 0) > 0 });
    return { played: true, blocked: false, reason: 'ok' };
  } catch (err) {
    console.error('[AudioAlerts] Error playing alert sound:', err);
    return { played: false, blocked: true, reason: 'playback_error' };
  }
}

export {
  PATTERNS as ALERT_AUDIO_PATTERNS,
  COOLDOWN_MS as ALERT_AUDIO_COOLDOWNS,
  REPEAT_INTERVAL_MS as ALERT_REPEAT_INTERVALS,
};
