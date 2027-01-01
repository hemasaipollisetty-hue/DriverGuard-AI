/**
 * Singleton Web Audio alert manager with explicit user-gesture unlocking,
 * distinct per-category alarm patterns, non-overlapping playback, and cooldowns.
 */

const COOLDOWN_MS = {
  warning: 4500,
  high: 3500,
  critical: 2500,
};

const PATTERNS = {
  // Drowsiness caution: two clear ascending beeps
  drowsiness_warning: [
    { freq: 560, type: 'sine', duration: 0.16, offset: 0.0, volume: 0.18 },
    { freq: 660, type: 'sine', duration: 0.18, offset: 0.22, volume: 0.18 },
  ],
  // Critical/high drowsiness: three sharp urgent alternating beeps
  drowsiness_critical: [
    { freq: 880, type: 'sawtooth', duration: 0.18, offset: 0.0, volume: 0.20 },
    { freq: 660, type: 'sawtooth', duration: 0.18, offset: 0.23, volume: 0.20 },
    { freq: 880, type: 'sawtooth', duration: 0.24, offset: 0.46, volume: 0.22 },
  ],
  // High-priority / critical cardiac distress: distinct rapid 4-pulse alarm
  cardiac_distress_urgent: [
    { freq: 980, type: 'square', duration: 0.14, offset: 0.0, volume: 0.18 },
    { freq: 740, type: 'square', duration: 0.14, offset: 0.18, volume: 0.18 },
    { freq: 980, type: 'square', duration: 0.14, offset: 0.36, volume: 0.20 },
    { freq: 740, type: 'square', duration: 0.22, offset: 0.54, volume: 0.20 },
  ],
  // Alcohol-risk caution/high: distinct lower two-tone chime
  alcohol_risk: [
    { freq: 480, type: 'triangle', duration: 0.18, offset: 0.0, volume: 0.20 },
    { freq: 390, type: 'triangle', duration: 0.22, offset: 0.24, volume: 0.20 },
  ],
  default_warning: [
    { freq: 540, type: 'sine', duration: 0.22, offset: 0.0, volume: 0.16 },
  ],
};

let sharedCtx = null;
let activeNodes = [];
let endTimer = null;
let lastPlayedByCategory = new Map();

function getAudioContextClass() {
  if (typeof window === 'undefined') return null;
  return window.AudioContext || window.webkitAudioContext || null;
}

function getOrCreateContext() {
  const AudioCtx = getAudioContextClass();
  if (!AudioCtx) return null;
  if (!sharedCtx || sharedCtx.state === 'closed') {
    sharedCtx = new AudioCtx();
  }
  return sharedCtx;
}

function selectPattern(category, severity) {
  const cat = String(category || '').toLowerCase();
  const sev = String(severity || 'warning').toLowerCase();
  if (cat === 'cardiac_distress') {
    return PATTERNS.cardiac_distress_urgent;
  }
  if (cat === 'drowsiness') {
    return sev === 'critical' || sev === 'high'
      ? PATTERNS.drowsiness_critical
      : PATTERNS.drowsiness_warning;
  }
  if (cat === 'alcohol_risk') {
    return PATTERNS.alcohol_risk;
  }
  if (sev === 'critical') return PATTERNS.drowsiness_critical;
  if (sev === 'high') return PATTERNS.cardiac_distress_urgent;
  return PATTERNS.default_warning;
}

export function stopAlertSound() {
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

export function resetAudioCooldowns() {
  lastPlayedByCategory.clear();
}

/**
 * Create/resume the shared AudioContext inside a direct user click handler
 * so browser autoplay policies allow subsequent WebSocket alert playback.
 */
export async function unlockAudio() {
  const ctx = getOrCreateContext();
  if (!ctx) {
    return {
      supported: false,
      unlocked: false,
      blocked: true,
      message: 'Web Audio is not supported in this browser.',
    };
  }
  try {
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    // Play a tiny silent buffer to reliably unlock audio output on Safari/Chrome
    if (ctx.state === 'running') {
      const buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      src.start(0);
    }
    const unlocked = ctx.state === 'running';
    return {
      supported: true,
      unlocked,
      blocked: !unlocked,
      message: unlocked ? '' : 'Browser blocked alert audio. Click Enable Audio to allow warning sounds.',
    };
  } catch {
    return {
      supported: true,
      unlocked: false,
      blocked: true,
      message: 'Browser blocked alert audio. Click Enable Audio to allow warning sounds.',
    };
  }
}

/**
 * Play a distinct non-overlapping warning tone for an alert event.
 * Returns { played, blocked, reason }.
 */
export async function playAlertSound(alert) {
  if (!alert) return { played: false, blocked: false, reason: 'no_alert' };

  const category = String(alert.category || 'general').toLowerCase();
  const severity = String(alert.severity || 'warning').toLowerCase();
  const now = Date.now();
  const cooldown = COOLDOWN_MS[severity] ?? COOLDOWN_MS.warning;
  const lastTs = lastPlayedByCategory.get(category) ?? 0;

  if (now - lastTs < cooldown) {
    return { played: false, blocked: false, reason: 'cooldown' };
  }

  const ctx = getOrCreateContext();
  if (!ctx) {
    return { played: false, blocked: true, reason: 'unsupported' };
  }

  if (ctx.state === 'suspended') {
    try {
      await ctx.resume();
    } catch {
      return { played: false, blocked: true, reason: 'autoplay_blocked' };
    }
  }

  if (ctx.state !== 'running') {
    return { played: false, blocked: true, reason: 'autoplay_blocked' };
  }

  // Prevent overlapping tones if a new alert arrives mid-playback
  stopAlertSound();
  lastPlayedByCategory.set(category, now);

  const notes = selectPattern(category, severity);
  const startBase = ctx.currentTime + 0.02;
  let maxEnd = 0;

  for (const note of notes) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = note.type;
    osc.frequency.setValueAtTime(note.freq, startBase + note.offset);

    const t0 = startBase + note.offset;
    const t1 = t0 + note.duration;
    // Short fade-in / exponential fade-out envelope for clean, audible tone without clicks
    gain.gain.setValueAtTime(0.0001, t0);
    gain.gain.linearRampToValueAtTime(note.volume, t0 + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, t1);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t0);
    osc.stop(t1 + 0.01);

    activeNodes.push({ osc, gain });
    maxEnd = Math.max(maxEnd, note.offset + note.duration + 0.05);
  }

  endTimer = setTimeout(() => {
    stopAlertSound();
  }, Math.ceil(maxEnd * 1000) + 60);

  return { played: true, blocked: false, reason: 'ok' };
}

export function getAudioStatus() {
  if (!getAudioContextClass()) {
    return { supported: false, state: 'unsupported', blocked: true };
  }
  const state = sharedCtx ? sharedCtx.state : 'uninitialized';
  return { supported: true, state, blocked: state === 'suspended' };
}

export { PATTERNS as ALERT_AUDIO_PATTERNS, COOLDOWN_MS as ALERT_AUDIO_COOLDOWNS };
