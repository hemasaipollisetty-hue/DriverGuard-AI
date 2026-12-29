import { buildMonitorWsUrl } from './api';

export class MonitorSocket {
  constructor({ token, sessionId, onMessage, onOpen, onClose, onError }) {
    this.token = token;
    this.sessionId = sessionId;
    this.onMessage = onMessage;
    this.onOpen = onOpen;
    this.onClose = onClose;
    this.onError = onError;
    this.ws = null;
    this.awaitingResponse = false;
  }

  connect() {
    const url = buildMonitorWsUrl(this.token, this.sessionId);
    this.ws = new WebSocket(url);
    this.ws.onopen = () => {
      this.awaitingResponse = false;
      this.onOpen?.();
    };
    this.ws.onmessage = (event) => {
      this.awaitingResponse = false;
      try {
        const data = JSON.parse(event.data);
        this.onMessage?.(data);
      } catch (err) {
        this.onError?.(err);
      }
    };
    this.ws.onerror = (err) => {
      this.awaitingResponse = false;
      this.onError?.(err);
    };
    this.ws.onclose = (event) => {
      this.awaitingResponse = false;
      this.onClose?.(event);
    };
  }

  isReady() {
    return this.ws && this.ws.readyState === WebSocket.OPEN && !this.awaitingResponse;
  }

  sendFrame(imageDataUrl) {
    if (!this.isReady()) return false;
    this.awaitingResponse = true;
    this.ws.send(JSON.stringify({ type: 'frame', image: imageDataUrl }));
    return true;
  }

  sendReset() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'reset' }));
    }
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}
