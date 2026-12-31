import React, { useEffect, useRef, useState } from 'react';
import { Camera, CameraOff, Radio } from 'lucide-react';

const BOX_COLORS = {
  face: '#38bdf8',
  eye: '#22c55e',
  alcohol_container: '#f59e0b',
  posture: '#f43f5e',
  warning: '#eab308',
};

function formatCameraError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Camera permission was denied by the browser or operating system. Allow camera access and try again.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No webcam was found on this device. Connect a camera and try again.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Camera is currently in use by another application or browser tab. Close it and try again.';
  }
  if (name === 'OverconstrainedError') {
    return 'Camera does not support the requested video settings.';
  }
  if (name === 'SecurityError') {
    return 'Camera access requires a secure HTTPS or localhost connection.';
  }
  return err?.message || 'Unable to access webcam. Please check camera permissions and device availability.';
}

export default function VideoFeed({
  isMonitoring,
  telemetry,
  canCapture,
  onFrameCapture,
  captureIntervalMs = 220,
  cameraError,
  onCameraError,
  onCameraReady,
}) {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const [cameraReady, setCameraReady] = useState(false);

  // Start / stop webcam stream
  useEffect(() => {
    let active = true;

    function stopCamera() {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => {
          try {
            t.stop();
          } catch {
            // Ignore track stop errors
          }
        });
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setCameraReady(false);
    }

    async function startCamera() {
      stopCamera();
      if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
        const msg = 'This browser does not support webcam access (getUserMedia unavailable).';
        console.error('[VideoFeed]', msg);
        onCameraError?.(msg);
        return;
      }

      console.info('[VideoFeed] Requesting webcam access via getUserMedia...');
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
          audio: false,
        });
        if (!active) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        const video = videoRef.current;
        if (!video) {
          stream.getTracks().forEach((t) => t.stop());
          streamRef.current = null;
          return;
        }
        video.srcObject = stream;
        await video.play();
        if (!active) {
          stopCamera();
          return;
        }

        // Wait briefly for valid frame dimensions if metadata isn't populated immediately
        if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
          await new Promise((resolve) => {
            const done = () => {
              video.removeEventListener('loadeddata', done);
              resolve();
            };
            video.addEventListener('loadeddata', done, { once: true });
            setTimeout(done, 1500);
          });
        }
        if (!active) {
          stopCamera();
          return;
        }
        console.info('[VideoFeed] Camera ready:', {
          readyState: video.readyState,
          width: video.videoWidth,
          height: video.videoHeight,
        });
        setCameraReady(true);
        onCameraError?.('');
        onCameraReady?.({ width: video.videoWidth, height: video.videoHeight });
      } catch (err) {
        if (!active) return;
        const msg = formatCameraError(err);
        console.error('[VideoFeed] Webcam error:', err?.name, err?.message);
        stopCamera();
        onCameraError?.(msg);
      }
    }

    if (isMonitoring) {
      startCamera();
    } else {
      stopCamera();
    }

    return () => {
      active = false;
      stopCamera();
    };
  }, [isMonitoring, onCameraError, onCameraReady]);

  // Periodically capture JPEG frames and send upward
  useEffect(() => {
    if (!isMonitoring || !cameraReady) return;
    const id = setInterval(() => {
      if (canCapture && !canCapture()) return;
      const video = videoRef.current;
      const canvas = captureCanvasRef.current;
      if (!video || !canvas || video.readyState < 2) return;
      const w = video.videoWidth;
      const h = video.videoHeight;
      if (!w || !h) return;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, w, h);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.72);
      onFrameCapture?.(dataUrl);
    }, captureIntervalMs);

    return () => clearInterval(id);
  }, [isMonitoring, cameraReady, captureIntervalMs, canCapture, onFrameCapture]);

  // Draw detection bounding boxes and landmarks on overlay canvas
  useEffect(() => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const frameW = telemetry?.frame_size?.width || video.videoWidth || 640;
    const frameH = telemetry?.frame_size?.height || video.videoHeight || 480;
    if (canvas.width !== frameW || canvas.height !== frameH) {
      canvas.width = frameW;
      canvas.height = frameH;
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!isMonitoring || !telemetry) return;

    // Sparse MediaPipe landmarks preview
    const pts = telemetry.drowsiness?.landmarks_preview || [];
    if (pts.length > 0) {
      ctx.fillStyle = '#38bdf8';
      pts.forEach(([x, y]) => {
        ctx.beginPath();
        ctx.arc(x, y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Bounding boxes
    const boxes = telemetry.boxes || [];
    boxes.forEach((box) => {
      const color = BOX_COLORS[box.category] || '#38bdf8';
      const width = box.x2 - box.x1;
      const height = box.y2 - box.y1;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(box.x1, box.y1, width, height);

      const labelText = `${box.label} ${(box.confidence * 100).toFixed(0)}%`;
      ctx.font = '600 12px Inter, sans-serif';
      const textWidth = ctx.measureText(labelText).width;
      const labelY = Math.max(20, box.y1 - 6);
      ctx.fillStyle = color;
      ctx.fillRect(box.x1, labelY - 15, textWidth + 10, 19);
      ctx.fillStyle = '#070b14';
      ctx.fillText(labelText, box.x1 + 5, labelY - 2);
    });
  }, [isMonitoring, telemetry]);

  return (
    <div className="card relative overflow-hidden p-0">
      <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-2.5 text-xs">
        <div className="flex items-center gap-2">
          {isMonitoring && cameraReady ? (
            <>
              <Radio className="h-3.5 w-3.5 animate-pulse text-emerald-400" />
              <span className="font-semibold text-emerald-300">LIVE MONITORING</span>
            </>
          ) : (
            <>
              <CameraOff className="h-3.5 w-3.5 text-slate-400" />
              <span className="font-medium text-slate-400">CAMERA STANDBY</span>
            </>
          )}
        </div>

        <div className="flex items-center gap-4 text-slate-400 tabular-nums">
          <span>FPS: <strong className="text-slate-100">{telemetry?.fps ?? 0}</strong></span>
          <span>Latency: <strong className="text-slate-100">{telemetry?.latency_ms ?? 0} ms</strong></span>
          <span>Frames: <strong className="text-slate-100">{telemetry?.frames_processed ?? 0}</strong></span>
        </div>
      </div>

      <div className="relative aspect-[4/3] w-full bg-cockpit-950">
        <video
          ref={videoRef}
          muted
          playsInline
          className={`h-full w-full object-cover ${isMonitoring && cameraReady ? 'opacity-100' : 'opacity-0'}`}
        />
        <canvas
          ref={overlayRef}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover"
        />
        <canvas ref={captureCanvasRef} className="hidden" />

        {!isMonitoring && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-6 text-center">
            <div className="rounded-2xl border border-slate-800 bg-cockpit-900/80 p-4 text-sky-400">
              <Camera className="h-8 w-8" />
            </div>
            <div>
              <p className="text-sm font-semibold text-slate-200">Ready to monitor driver</p>
              <p className="mt-1 max-w-sm text-xs text-slate-400">
                Click <strong className="text-sky-300">Start Monitoring</strong> to activate your webcam and
                stream frames in real time to the AI detection pipeline.
              </p>
            </div>
          </div>
        )}

        {isMonitoring && cameraError && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-cockpit-950/90 px-6 text-center">
            <CameraOff className="mb-2 h-8 w-8 text-rose-400" />
            <p className="text-sm font-semibold text-rose-300">Camera Error</p>
            <p className="mt-1 max-w-sm text-xs text-slate-300">{cameraError}</p>
          </div>
        )}
      </div>
    </div>
  );
}
