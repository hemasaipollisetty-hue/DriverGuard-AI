import { buildMonitorWsUrl } from './api';

const MAX_RECONNECT_ATTEMPTS = 2;

function redactToken(url) {
  return url.replace(/token=[^&]+/i, 'token=***');
}

export class MonitorSocket {
  constructor({ token, sessionId, onMessage, onOpen, onClose, onError, onReconnecting }) {
    this.token = token;
    this.sessionId = sessionId;
    this.onMessage = onMessage;
    this.onOpen = onOpen;
    this.onClose = onClose;
    this.onError = onError;
    this.onReconnecting = onReconnecting;
    this.ws = null;
    this.awaitingResponse = false;
    this.manualClose = false;
    this.reconnectAttempts = 0;
    this.reconnectTimer = null;
  }

  connect() {
    this._clearReconnectTimer();
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      console.debug('[MonitorSocket] Closing existing socket before reconnecting.');
      const stale = this.ws;
      stale.onopen = null;
      stale.onmessage = null;
      stale.onerror = null;
      stale.onclose = null;
      stale.close();
      this.ws = null;
    }

    this.manualClose = false;
    const url = buildMonitorWsUrl(this.token, this.sessionId);
    console.info('[MonitorSocket] Connecting to', redactToken(url));

    let socket;
    try {
      socket = new WebSocket(url);
    } catch (err) {
      this.onError?.(err);
      this.onClose?.({ code: 1006, reason: err?.message || 'Failed to create WebSocket', unexpected: true });
      return;
    }

    this.ws = socket;
    let hadError = false;

    socket.onopen = () => {
      if (this.ws !== socket) return;
      this.awaitingResponse = false;
      this.reconnectAttempts = 0;
      console.info('[MonitorSocket] Connected for session', this.sessionId);
      this.onOpen?.();
    };

    socket.onmessage = (event) => {
      if (this.ws !== socket) return;
      this.awaitingResponse = false;
      try {
        const data = JSON.parse(event.data);
        this.onMessage?.(data);
      } catch (err) {
        console.error('[MonitorSocket] Failed to parse message:', err);
        this.onError?.(err);
      }
    };

    socket.onerror = (err) => {
      if (this.ws !== socket) return;
      hadError = true;
      this.awaitingResponse = false;
      console.error('[MonitorSocket] WebSocket error:', err);
      this.onError?.(err);
    };

    socket.onclose = (event) => {
      if (this.ws !== socket) return;
      this.awaitingResponse = false;
      this.ws = null;

      const code = event?.code ?? 1006;
      const unexpected = !this.manualClose && code !== 1000;
      console.info('[MonitorSocket] Closed:', { code, reason: event?.reason || '', unexpected });

      // Never auto-retry invalid/expired auth (4401 or rejected handshake before accept)
      if (unexpected && code !== 4401 && this.reconnectAttempts < MAX_RECONNECT_ATTEMPTS) {
        this.reconnectAttempts += 1;
        const delayMs = 1500 * this.reconnectAttempts;
        console.warn(`[MonitorSocket] Scheduling reconnect attempt ${this.reconnectAttempts}/${MAX_RECONNECT_ATTEMPTS} in ${delayMs}ms`);
        this.onReconnecting?.(this.reconnectAttempts, MAX_RECONNECT_ATTEMPTS);
        this.reconnectTimer = setTimeout(() => {
          if (!this.manualClose) this.connect();
        }, delayMs);
        return;
      }

      this.onClose?.({ ...event, code, hadError, unexpected });
    };
  }

  _clearReconnectTimer() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  isOpen() {
    return Boolean(this.ws && this.ws.readyState === WebSocket.OPEN);
  }

  isReady() {
    return this.isOpen() && !this.awaitingResponse;
  }

  sendFrame(imageDataUrl) {
    if (!this.isReady()) return false;
    this.awaitingResponse = true;
    try {
      this.ws.send(JSON.stringify({ type: 'frame', image: imageDataUrl }));
      return true;
    } catch (err) {
      this.awaitingResponse = false;
      console.error('[MonitorSocket] Failed to send frame:', err);
      this.onError?.(err);
      return false;
    }
  }

  sendReset() {
    if (this.isOpen()) {
      this.ws.send(JSON.stringify({ type: 'reset' }));
    }
  }

  disconnect() {
    this.manualClose = true;
    this._clearReconnectTimer();
    this.awaitingResponse = false;
    if (this.ws) {
      const socket = this.ws;
      this.ws = null;
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      try {
        socket.close(1000, 'Client stopped monitoring');
      } catch {
        // Ignore close errors
      }
    }
  }
}
