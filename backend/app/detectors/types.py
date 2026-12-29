"""Shared data structures for detector inputs and explainable outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class BoundingBox:
    """Normalized or pixel bounding box for UI overlays."""

    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    category: str = "face"  # face | eye | alcohol_container | posture | warning

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 3),
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "category": self.category,
        }


@dataclass
class DrowsinessResult:
    score: float  # 0..100
    status: str  # alert | drowsy | severe_drowsy | no_face
    engine: str  # mediapipe_face_mesh | opencv_fallback
    face_detected: bool
    ear: Optional[float]
    left_ear: Optional[float]
    right_ear: Optional[float]
    mar: Optional[float]
    eyes_closed: bool
    eye_closure_duration_sec: float
    yawning: bool
    yawn_duration_sec: float
    blink_count: int
    blink_rate_per_min: float
    perclos: float
    head_pitch: Optional[float]
    head_yaw: Optional[float]
    head_roll: Optional[float]
    face_box: Optional[Tuple[int, int, int, int]]  # x1, y1, x2, y2
    reasons: List[str] = field(default_factory=list)
    boxes: List[BoundingBox] = field(default_factory=list)
    landmarks_preview: List[List[int]] = field(default_factory=list)  # Sparse landmark pts for overlay
    brightness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "status": self.status,
            "engine": self.engine,
            "face_detected": self.face_detected,
            "ear": round(self.ear, 4) if self.ear is not None else None,
            "left_ear": round(self.left_ear, 4) if self.left_ear is not None else None,
            "right_ear": round(self.right_ear, 4) if self.right_ear is not None else None,
            "mar": round(self.mar, 4) if self.mar is not None else None,
            "eyes_closed": self.eyes_closed,
            "eye_closure_duration_sec": round(self.eye_closure_duration_sec, 2),
            "yawning": self.yawning,
            "yawn_duration_sec": round(self.yawn_duration_sec, 2),
            "blink_count": self.blink_count,
            "blink_rate_per_min": round(self.blink_rate_per_min, 1),
            "perclos": round(self.perclos, 3),
            "head_pitch": round(self.head_pitch, 1) if self.head_pitch is not None else None,
            "head_yaw": round(self.head_yaw, 1) if self.head_yaw is not None else None,
            "head_roll": round(self.head_roll, 1) if self.head_roll is not None else None,
            "reasons": list(self.reasons),
            "brightness": round(self.brightness, 1),
            "landmarks_preview": self.landmarks_preview,
        }


@dataclass
class AlcoholResult:
    score: float  # 0..100
    status: str  # normal | watch | suspected_impairment_risk
    engine: str  # yolo_custom | yolo_coco | behavioral_only
    yolo_available: bool
    yolo_status: str  # active_custom | active_coco | ultralytics_not_installed | weights_missing | disabled
    model_name: Optional[str]
    containers_detected: List[Dict[str, Any]]
    container_persist_sec: float
    behavioral_sway_score: float
    yaw_std_deg: float
    roll_std_deg: float
    indicator_count: int
    reasons: List[str] = field(default_factory=list)
    boxes: List[BoundingBox] = field(default_factory=list)
    disclaimer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "status": self.status,
            "engine": self.engine,
            "yolo_available": self.yolo_available,
            "yolo_status": self.yolo_status,
            "model_name": self.model_name,
            "containers_detected": self.containers_detected,
            "container_persist_sec": round(self.container_persist_sec, 2),
            "behavioral_sway_score": round(self.behavioral_sway_score, 2),
            "yaw_std_deg": round(self.yaw_std_deg, 2),
            "roll_std_deg": round(self.roll_std_deg, 2),
            "indicator_count": self.indicator_count,
            "reasons": list(self.reasons),
            "disclaimer": self.disclaimer,
        }


@dataclass
class DistressResult:
    score: float  # 0..100
    status: str  # normal | watch | possible_distress | emergency_alert
    engine: str  # mediapipe_pose_and_motion | opencv_posture_and_motion
    head_droop_duration_sec: float
    unresponsive_duration_sec: float
    motion_energy: float
    posture_drop_ratio: float
    face_lost_after_drop: bool
    luminance_shift_pct: float
    reasons: List[str] = field(default_factory=list)
    boxes: List[BoundingBox] = field(default_factory=list)
    disclaimer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "status": self.status,
            "engine": self.engine,
            "head_droop_duration_sec": round(self.head_droop_duration_sec, 2),
            "unresponsive_duration_sec": round(self.unresponsive_duration_sec, 2),
            "motion_energy": round(self.motion_energy, 3),
            "posture_drop_ratio": round(self.posture_drop_ratio, 3),
            "face_lost_after_drop": self.face_lost_after_drop,
            "luminance_shift_pct": round(self.luminance_shift_pct, 1),
            "reasons": list(self.reasons),
            "disclaimer": self.disclaimer,
        }
