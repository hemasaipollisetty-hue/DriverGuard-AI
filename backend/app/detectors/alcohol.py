"""Alcohol-related impairment risk detector.

Combines TWO independent signal families so the system NEVER relies on a single cue:
  1. YOLOv8 / YOLO11 object detection for visible containers (custom alcohol weights
     preferred; pretrained COCO bottle/wine-glass classes as secondary mode).
  2. Temporal behavioral sway cues from head-pose variance (yaw/roll std dev) and
     drowsiness indicators.

Honesty guarantee:
  - If `ultralytics` is not installed or weights are missing, `yolo_available` is False
    and NO fake container boxes are emitted.
  - Visual cues indicate *possible risk only*, never confirmed BAC or intoxication.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.app.config import ALCOHOL_DISCLAIMER, ThresholdConfig, settings
from backend.app.detectors.types import AlcoholResult, BoundingBox, DrowsinessResult

# COCO container classes relevant when running general pretrained YOLO weights
COCO_CONTAINER_CLASSES = {
    "bottle",
    "wine glass",
    "cup",
}
# Custom alcohol dataset classes (matches ml/datasets/alcohol_data.yaml)
CUSTOM_ALCOHOL_CLASSES = {
    "alcohol_bottle",
    "beer_can",
    "wine_glass",
    "liquor_bottle",
    "drinking_cup",
    "bottle",
    "can",
}


class AlcoholRiskDetector:
    """Multi-indicator alcohol-related visual risk detector."""

    def __init__(
        self,
        thresholds: Optional[ThresholdConfig] = None,
        enable_yolo: Optional[bool] = None,
        custom_weights: Optional[Path] = None,
        fallback_weights: Optional[Path] = None,
    ):
        self.t = thresholds or settings.thresholds
        self._model = None
        self._model_name: Optional[str] = None
        self._yolo_available = False
        self._yolo_status = "disabled"
        self._engine_name = "behavioral_only"
        self._is_custom = False

        should_try = settings.enable_yolo if enable_yolo is None else enable_yolo
        if should_try:
            self._init_yolo(
                custom_weights or settings.yolo_alcohol_weights,
                fallback_weights or settings.yolo_fallback_weights,
            )

        # Temporal state
        self._pose_history: Deque[Tuple[float, float, float]] = deque()  # (ts, yaw, roll)
        self._container_since: Optional[float] = None
        self._frame_counter: int = 0
        self._last_detections: List[Dict[str, Any]] = []
        self._last_boxes: List[BoundingBox] = []

    def _configure_torch_threads(self, num_threads: int = 2) -> None:
        """Limit PyTorch CPU threads safely to reduce contention with MediaPipe XNNPACK."""
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available() and torch.get_num_threads() != num_threads:
                torch.set_num_threads(num_threads)
        except Exception:
            pass

    def _init_yolo(self, custom_weights: Path, fallback_weights: Path) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception:
            self._yolo_status = "ultralytics_not_installed"
            self._engine_name = "behavioral_only"
            return

        self._configure_torch_threads(2)

        if custom_weights.exists():
            try:
                self._model = YOLO(str(custom_weights))
                self._model_name = custom_weights.name
                self._is_custom = True
                self._yolo_available = True
                self._yolo_status = "active_custom"
                self._engine_name = "yolo_custom"
                return
            except Exception:
                pass

        if fallback_weights.exists():
            try:
                self._model = YOLO(str(fallback_weights))
                self._model_name = fallback_weights.name
                self._is_custom = False
                self._yolo_available = True
                self._yolo_status = "active_coco"
                self._engine_name = "yolo_coco"
                return
            except Exception:
                pass

        self._yolo_status = "weights_missing"
        self._engine_name = "behavioral_only"

    @property
    def engine_name(self) -> str:
        return self._engine_name

    @property
    def yolo_status(self) -> str:
        return self._yolo_status

    def reset(self) -> None:
        self._pose_history.clear()
        self._container_since = None
        self._frame_counter = 0
        self._last_detections = []
        self._last_boxes = []

    def _run_yolo(self, frame_bgr: np.ndarray) -> Tuple[List[Dict[str, Any]], List[BoundingBox]]:
        if not self._yolo_available or self._model is None:
            return [], []

        allowed = CUSTOM_ALCOHOL_CLASSES if self._is_custom else COCO_CONTAINER_CLASSES
        results = self._model.predict(
            source=frame_bgr,
            imgsz=320,
            max_det=10,
            conf=self.t.yolo_confidence,
            verbose=False,
        )
        detections: List[Dict[str, Any]] = []
        boxes: List[BoundingBox] = []

        if not results:
            return detections, boxes

        res = results[0]
        names = getattr(res, "names", {}) or {}
        if res.boxes is None:
            return detections, boxes

        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            label = str(names.get(cls_id, cls_id)).lower()
            conf = float(box.conf[0].item())
            if label not in allowed:
                continue
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = [int(v) for v in coords]
            detections.append(
                {
                    "label": label,
                    "confidence": round(conf, 3),
                    "is_custom_alcohol_class": self._is_custom,
                    "bbox": [x1, y1, x2, y2],
                }
            )
            boxes.append(
                BoundingBox(
                    label=f"{label} (container)",
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    category="alcohol_container",
                )
            )
        return detections, boxes

    def analyze(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        drowsiness: DrowsinessResult,
        run_inference_every_n: int = 2,
    ) -> AlcoholResult:
        self._frame_counter += 1

        # Throttle YOLO to every Nth frame to keep FPS smooth while retaining latest real boxes
        if self._yolo_available and (self._frame_counter == 1 or self._frame_counter % max(1, run_inference_every_n) == 0):
            self._last_detections, self._last_boxes = self._run_yolo(frame_bgr)
        elif not self._yolo_available:
            self._last_detections = []
            self._last_boxes = []

        # Track head-pose sway over rolling window
        if drowsiness.face_detected and drowsiness.head_yaw is not None:
            roll = drowsiness.head_roll if drowsiness.head_roll is not None else 0.0
            self._pose_history.append((timestamp, drowsiness.head_yaw, roll))

        cutoff = timestamp - self.t.alcohol_window_sec
        while self._pose_history and self._pose_history[0][0] < cutoff:
            self._pose_history.popleft()

        if len(self._pose_history) >= 6:
            yaws = np.array([p[1] for p in self._pose_history], dtype=np.float64)
            rolls = np.array([p[2] for p in self._pose_history], dtype=np.float64)
            yaw_std = float(np.std(yaws))
            roll_std = float(np.std(rolls))
        else:
            yaw_std = 0.0
            roll_std = 0.0

        # Track container persistence
        has_container = len(self._last_detections) > 0
        if has_container:
            if self._container_since is None:
                self._container_since = timestamp
            container_persist = max(0.0, timestamp - self._container_since)
        else:
            self._container_since = None
            container_persist = 0.0

        # Multi-indicator fusion
        score = 0.0
        reasons: List[str] = []
        indicator_count = 0

        if has_container and container_persist >= self.t.container_persist_sec:
            indicator_count += 1
            best_label = self._last_detections[0]["label"]
            best_conf = self._last_detections[0]["confidence"]
            weight = 48.0 if self._is_custom else 28.0
            score += weight
            if self._is_custom:
                reasons.append(f"Alcohol-class container detected: {best_label} ({best_conf:.0%}, {container_persist:.1f}s)")
            else:
                reasons.append(
                    f"Generic container detected ({best_label}, {best_conf:.0%}) — requires custom alcohol weights to classify."
                )

        sway_score = 0.0
        if yaw_std >= self.t.sway_yaw_std_threshold:
            sway_score += min(30.0, (yaw_std - self.t.sway_yaw_std_threshold) * 2.5 + 14.0)
            indicator_count += 1
            reasons.append(f"Elevated head-yaw sway (σ={yaw_std:.1f}° over {self.t.alcohol_window_sec:.0f}s)")
        if roll_std >= self.t.sway_roll_std_threshold:
            sway_score += min(24.0, (roll_std - self.t.sway_roll_std_threshold) * 2.5 + 12.0)
            indicator_count += 1
            reasons.append(f"Erratic head-roll variance (σ={roll_std:.1f}°)")

        if drowsiness.score >= 55.0 and drowsiness.yawning:
            sway_score += 12.0
            indicator_count += 1
            reasons.append("Co-occurring fatigue/sluggishness cue")

        score += min(50.0, sway_score)

        # Multi-indicator bonus only when BOTH object and behavioral cues agree
        if has_container and container_persist >= self.t.container_persist_sec and sway_score >= 12.0:
            score += 16.0
            reasons.append("Multiple impairment indicators co-occurred")

        # Without YOLO active, cap score at 50 so behavioral sway alone never claims container detection
        if not self._yolo_available:
            score = min(50.0, score)
            if self._yolo_status == "ultralytics_not_installed":
                reasons.append("YOLO inactive (ultralytics not installed); running behavioral sway analysis only.")
            elif self._yolo_status == "weights_missing":
                reasons.append("YOLO weights missing in ml/weights/; running behavioral sway analysis only.")

        score = max(0.0, min(100.0, score))
        if not math.isfinite(score):
            score = 0.0

        if score >= 60.0 and indicator_count >= 2:
            status = "suspected_impairment_risk"
        elif score >= 28.0:
            status = "watch"
        else:
            status = "normal"

        return AlcoholResult(
            score=score,
            status=status,
            engine=self._engine_name,
            yolo_available=self._yolo_available,
            yolo_status=self._yolo_status,
            model_name=self._model_name,
            containers_detected=list(self._last_detections),
            container_persist_sec=container_persist,
            behavioral_sway_score=min(100.0, sway_score * 2.0),
            yaw_std_deg=yaw_std,
            roll_std_deg=roll_std,
            indicator_count=indicator_count,
            reasons=reasons,
            boxes=list(self._last_boxes),
            disclaimer=ALCOHOL_DISCLAIMER,
        )
