"""Per-session frame processing pipeline combining all detectors and the risk engine."""

from __future__ import annotations

import base64
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

import cv2
import numpy as np

from backend.app.detectors.alcohol import AlcoholRiskDetector
from backend.app.detectors.distress import CardiacDistressDetector
from backend.app.detectors.drowsiness import DrowsinessDetector
from backend.app.risk_engine import AlertTrigger, RiskEngine


def decode_image_bytes(image_bytes: bytes) -> Optional[np.ndarray]:
    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


def decode_base64_frame(data_url: str) -> Optional[np.ndarray]:
    if not data_url:
        return None
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload)
    except Exception:
        return None
    return decode_image_bytes(raw)


class MonitoringPipeline:
    """Stateful pipeline for a single driver monitoring session."""

    def __init__(self):
        self.drowsiness = DrowsinessDetector()
        self.alcohol = AlcoholRiskDetector()
        self.distress = CardiacDistressDetector()
        self.risk_engine = RiskEngine()
        self._frame_times: Deque[float] = deque(maxlen=30)
        self.frames_processed: int = 0
        self.peak_risk_score: float = 0.0
        self.avg_fps: float = 0.0

    def engines_info(self) -> Dict[str, Any]:
        return {
            "drowsiness": self.drowsiness.engine_name,
            "alcohol": self.alcohol.engine_name,
            "yolo_status": self.alcohol.yolo_status,
            "distress": self.distress.engine_name,
        }

    def reset(self) -> None:
        self.drowsiness.reset()
        self.alcohol.reset()
        self.distress.reset()
        self.risk_engine.reset()
        self._frame_times.clear()
        self.frames_processed = 0
        self.peak_risk_score = 0.0
        self.avg_fps = 0.0

    def close(self) -> None:
        self.drowsiness.close()
        self.distress.close()

    def process_frame(
        self, frame_bgr: np.ndarray, timestamp: Optional[float] = None
    ) -> tuple[Dict[str, Any], List[AlertTrigger]]:
        t_start = time.perf_counter()
        ts = time.time() if timestamp is None else timestamp
        h, w = frame_bgr.shape[:2]

        frame_rgb = None
        if self.drowsiness.use_mediapipe or self.distress._pose is not None:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False

        drowsiness_res = self.drowsiness.analyze(frame_bgr, ts, frame_rgb=frame_rgb)
        alcohol_res = self.alcohol.analyze(frame_bgr, ts, drowsiness_res)
        distress_res = self.distress.analyze(frame_bgr, ts, drowsiness_res, frame_rgb=frame_rgb)
        risk = self.risk_engine.evaluate(ts, drowsiness_res, alcohol_res, distress_res)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self._frame_times.append(elapsed_ms)
        avg_ms = sum(self._frame_times) / max(1, len(self._frame_times))
        self.avg_fps = round(1000.0 / max(1.0, avg_ms), 1)
        self.frames_processed += 1
        self.peak_risk_score = max(self.peak_risk_score, risk.overall_score)

        boxes = [b.to_dict() for b in (drowsiness_res.boxes + alcohol_res.boxes + distress_res.boxes)]

        payload: Dict[str, Any] = {
            "timestamp": ts,
            "frame_size": {"width": w, "height": h},
            "latency_ms": round(elapsed_ms, 1),
            "fps": self.avg_fps,
            "frames_processed": self.frames_processed,
            "engines": self.engines_info(),
            "drowsiness": drowsiness_res.to_dict(),
            "alcohol": alcohol_res.to_dict(),
            "distress": distress_res.to_dict(),
            "risk": risk.to_dict(),
            "boxes": boxes,
        }
        return payload, risk.triggers
