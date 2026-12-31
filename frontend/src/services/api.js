function stripTrailingSlash(url) {
  return (url || '').trim().replace(/\/+$/, '');
}

const API_BASE = stripTrailingSlash(import.meta.env.VITE_API_BASE_URL || '');

const TOKEN_KEY = 'dms_access_token';
const USER_KEY = 'dms_user';

export function getToken() {
  return localStorage.getItem(TOKEN_KEY) || '';
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function saveAuth(token, user) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuth() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

async function request(path, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (!(options.body instanceof FormData) && options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }

  const controller = new AbortController();
  const timeoutMs = options.timeoutMs ?? 60000;
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
      headers,
      body:
        options.body instanceof FormData || options.body === undefined
          ? options.body
          : JSON.stringify(options.body),
    });
  } catch (err) {
    if (err?.name === 'AbortError') {
      throw new Error(
        'Backend API timed out. On Render free tier the server may still be waking up—please wait a few seconds and try again.'
      );
    }
    throw new Error(
      'Cannot reach the backend API server. Please try again shortly or verify the server is running.'
    );
  } finally {
    clearTimeout(timeoutId);
  }

  const isAuthEndpoint = path === '/api/auth/login' || path === '/api/auth/register';
  const contentType = response.headers.get('content-type') || '';

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    if (contentType.includes('application/json')) {
      const errData = await response.json();
      if (Array.isArray(errData.detail)) {
        message = errData.detail
          .map((item) => {
            const loc = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : '';
            return loc ? `${loc}: ${item.msg}` : item.msg;
          })
          .join(' | ');
      } else if (typeof errData.detail === 'string') {
        message = errData.detail;
      }
    } else {
      const text = await response.text();
      if (text) message = text;
    }

    if (response.status === 401 && !isAuthEndpoint) {
      clearAuth();
      throw new Error('Session expired. Please sign in again.');
    }
    if (response.status >= 500 && !contentType.includes('application/json')) {
      throw new Error(
        'Backend API server is temporarily unavailable. Please try again shortly.'
      );
    }
    throw new Error(message);
  }

  if (contentType.includes('application/json')) {
    return response.json();
  }
  return response;
}

export const api = {
  // Auth
  login: (email, password) => request('/api/auth/login', { method: 'POST', body: { email, password } }),
  register: (payload) => request('/api/auth/register', { method: 'POST', body: payload }),
  me: () => request('/api/auth/me'),

  // Profile & Admin
  getProfile: () => request('/api/drivers/profile'),
  updateProfile: (payload) => request('/api/drivers/profile', { method: 'PUT', body: payload }),
  adminListDrivers: () => request('/api/drivers/admin/list'),
  adminToggleDriverStatus: (id, is_active) =>
    request(`/api/drivers/admin/${id}/status`, { method: 'PATCH', body: { is_active } }),
  adminSummary: () => request('/api/drivers/admin/summary'),

  // Monitor
  monitorStatus: () => request('/api/monitor/status'),
  analyzeFrame: (blob, sessionId) => {
    const form = new FormData();
    form.append('file', blob, 'frame.jpg');
    if (sessionId) form.append('session_id', String(sessionId));
    return request('/api/monitor/analyze-frame', { method: 'POST', body: form });
  },

  // Sessions & Incidents
  startSession: (camera_label) => request('/api/sessions/start', { method: 'POST', body: { camera_label } }),
  endSession: (id) => request(`/api/sessions/${id}/end`, { method: 'POST' }),
  listSessions: (limit = 25) => request(`/api/sessions?limit=${limit}`),
  listIncidents: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== '' && v !== null && v !== undefined) qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request(`/api/incidents${suffix}`);
  },
  incidentStats: () => request('/api/incidents/stats'),
  incidentDetail: (id) => request(`/api/incidents/${id}`),
  acknowledgeIncident: (id) => request(`/api/incidents/${id}/acknowledge`, { method: 'POST' }),
  exportIncidentsCsv: async () => {
    const token = getToken();
    const res = await fetch(`${API_BASE}/api/incidents/export`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) throw new Error('Failed to export CSV.');
    return res.blob();
  },
};

export function buildMonitorWsUrl(token, sessionId) {
  const configured = stripTrailingSlash(import.meta.env.VITE_WS_BASE_URL || '');
  let origin;
  if (configured) {
    origin = configured.replace(/^http:\/\//i, 'ws://').replace(/^https:\/\//i, 'wss://');
  } else if (API_BASE) {
    origin = API_BASE.replace(/^http:\/\//i, 'ws://').replace(/^https:\/\//i, 'wss://');
  } else {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    origin = `${protocol}//${window.location.host}`;
  }
  const qs = new URLSearchParams({ token });
  if (sessionId) qs.set('session_id', String(sessionId));
  return `${origin}/api/monitor/ws/monitor?${qs.toString()}`;
}
