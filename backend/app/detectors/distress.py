"""Potential cardiac/medical distress visual cue detector.

Monitors:
  - Prolonged severe downward head drooping
  - Sudden downward posture/face collapse relative to rolling baseline
  - Extended low-motion / unresponsiveness window (real frame-difference motion energy)
  - Face disappearance immediately following a sudden downward drop
  - Relative CIELAB luminance drop (lighting-sensitive experimental proxy only)

MEDICAL DISCLAIMER:
  A camera CANNOT diagnose a heart attack or any cardiac condition. Alerts represent
  unusual visual posture or unresponsiveness patterns requiring prompt human/medical assessment.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.config import CARDIAC_DISTRESS_DISCLAIMER, ThresholdConfig, settings
from backend.app.detectors.types import BoundingBox, DistressResult, DrowsinessResult


class CardiacDistressDetector:
    """Stateful posture, head-droop, and unresponsiveness visual detector."""

    def __init__(
        self,
        thresholds: Optional[ThresholdConfig] = None,
        enable_mediapipe: Optional[bool] = None,
        pose_interval_sec: float = 0.40,
        pose_cache_ttl_sec: float = 0.75,
    ):
        self.t = thresholds or settings.thresholds
        self._pose = None
        self._engine_name = "opencv_posture_and_motion"
        self._pose_interval_sec = max(0.0, float(pose_interval_sec))
        self._pose_cache_ttl_sec = max(0.0, float(pose_cache_ttl_sec))

        should_try_mp = settings.enable_mediapipe if enable_mediapipe is None else enable_mediapipe
        if should_try_mp:
            self._init_mediapipe_pose()

        # Temporal state
        self._prev_gray_small: Optional[np.ndarray] = None
        self._baseline_face_y: Optional[float] = None
        self._baseline_luma: Optional[float] = None
        self._droop_since: Optional[float] = None
        self._still_since: Optional[float] = None
        self._last_drop_ts: Optional[float] = None
        self._face_lost_since: Optional[float] = None
        self._motion_history: Deque[float] = deque(maxlen=30)
        self._last_nose_shoulder_delta: Optional[float] = None
        self._last_pose_ts: Optional[float] = None

    def _init_mediapipe_pose(self) -> None:
        try:
            import mediapipe as mp  # type: ignore

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=0,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._engine_name = "mediapipe_pose_and_motion"
        except Exception:
            self._pose = None
            self._engine_name = "opencv_posture_and_motion"

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def reset(self) -> None:
        self._prev_gray_small = None
        self._baseline_face_y = None
        self._baseline_luma = None
        self._droop_since = None
        self._still_since = None
        self._last_drop_ts = None
        self._face_lost_since = None
        self._motion_history.clear()
        self._last_nose_shoulder_delta = None
        self._last_pose_ts = None

    def close(self) -> None:
        if self._pose is not None:
            try:
                self._pose.close()
            except Exception:
                pass
            self._pose = None

    def _compute_motion_energy(self, frame_bgr: np.ndarray) -> float:
        """Mean absolute frame difference on a normalized 160x120 grayscale image."""
        small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (160, 120))
        if self._prev_gray_small is None:
            self._prev_gray_small = small
            return 0.0
        diff = cv2.absdiff(small, self._prev_gray_small)
        self._prev_gray_small = small
        return float(np.mean(diff))

    def _compute_luma_shift(self, frame_bgr: np.ndarray, face_box: Optional[Tuple[int, int, int, int]]) -> float:
        """Track relative facial luminance drop vs slow personal baseline (lighting-sensitive proxy)."""
        if face_box is None:
            return 0.0
        x1, y1, x2, y2 = face_box
        h, w = frame_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 16 or y2 - y1 < 16:
            return 0.0
        roi = frame_bgr[y1:y2, x1:x2]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        luma = float(np.mean(lab[:, :, 0]))
        if self._baseline_luma is None:
            self._baseline_luma = luma
            return 0.0
        pct_shift = ((luma - self._baseline_luma) / max(1.0, self._baseline_luma)) * 100.0
        # Adapt slowly to ambient lighting changes
        self._baseline_luma = 0.99 * self._baseline_luma + 0.01 * luma
        return pct_shift

    def _shoulder_drop_from_pose(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
        *,
        force: bool = False,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        if self._pose is None:
            return None

        if timestamp is not None and self._last_pose_ts is not None:
            age = timestamp - self._last_pose_ts
            if age < 0.0:
                # Timestamp moved backwards: invalidate cached Pose state and refresh.
                force = True
            elif not force and age < self._pose_interval_sec and age <= self._pose_cache_ttl_sec:
                return self._last_nose_shoulder_delta

        try:
            if frame_rgb is not None:
                rgb = frame_rgb
            else:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
            res = self._pose.process(rgb)
            if not res.pose_landmarks:
                delta: Optional[float] = None
            else:
                lms = res.pose_landmarks.landmark
                # 0 = nose, 11 = left shoulder, 12 = right shoulder
                nose_y = float(lms[0].y)
                shoulder_y = (float(lms[11].y) + float(lms[12].y)) / 2.0
                # Positive if nose approaches or falls below shoulder line
                delta = nose_y - shoulder_y
            self._last_nose_shoulder_delta = delta
            self._last_pose_ts = timestamp
            return delta
        except Exception:
            self._last_nose_shoulder_delta = None
            self._last_pose_ts = None
            return None

    def analyze(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        drowsiness: DrowsinessResult,
        *,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> DistressResult:
        h, w = frame_bgr.shape[:2]
        motion_energy = self._compute_motion_energy(frame_bgr)
        self._motion_history.append(motion_energy)
        smooth_motion = float(np.mean(self._motion_history))

        luma_shift = self._compute_luma_shift(frame_bgr, drowsiness.face_box)

        posture_drop_ratio = 0.0
        head_drooping = False
        face_lost_after_drop = False
        boxes: List[BoundingBox] = []

        if drowsiness.face_detected and drowsiness.face_box is not None:
            x1, y1, x2, y2 = drowsiness.face_box
            self._face_lost_since = None
            center_y_norm = ((y1 + y2) / 2.0) / max(1, h)
            if self._baseline_face_y is None:
                self._baseline_face_y = center_y_norm
            else:
                posture_drop_ratio = max(0.0, center_y_norm - self._baseline_face_y)
                # Slowly adapt upward or during minor adjustments
                if posture_drop_ratio < self.t.posture_drop_ratio * 0.5:
                    self._baseline_face_y = 0.97 * self._baseline_face_y + 0.03 * center_y_norm

            if posture_drop_ratio >= self.t.posture_drop_ratio:
                self._last_drop_ts = timestamp
                boxes.append(
                    BoundingBox(
                        label="Posture Drop",
                        confidence=min(0.95, 0.5 + posture_drop_ratio * 2.0),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        category="posture",
                    )
                )

            if drowsiness.head_pitch is not None and drowsiness.head_pitch <= self.t.head_droop_pitch_deg:
                head_drooping = True
        else:
            if self._face_lost_since is None:
                self._face_lost_since = timestamp
            if self._last_drop_ts is not None and (timestamp - self._last_drop_ts) <= 8.0:
                if (timestamp - self._face_lost_since) >= self.t.face_lost_after_drop_sec:
                    face_lost_after_drop = True

        # Optional MediaPipe Pose nose-to-shoulder collapse check.
        # Skip redundant Pose inference when Face Mesh already confirms head drooping.
        if not head_drooping:
            force_pose = (not drowsiness.face_detected) or (posture_drop_ratio >= self.t.posture_drop_ratio)
            nose_shoulder_delta = self._shoulder_drop_from_pose(
                frame_bgr,
                timestamp=timestamp,
                force=force_pose,
                frame_rgb=frame_rgb,
            )
            if nose_shoulder_delta is not None and nose_shoulder_delta > -0.04:
                head_drooping = True

        # Track prolonged head droop
        if head_drooping:
            if self._droop_since is None:
                self._droop_since = timestamp
            droop_dur = max(0.0, timestamp - self._droop_since)
        else:
            self._droop_since = None
            droop_dur = 0.0

        # Track extended low motion / potential unresponsiveness
        is_still = (
            len(self._motion_history) >= 5
            and smooth_motion < self.t.unresponsive_motion_threshold
            and (drowsiness.eyes_closed or head_drooping or not drowsiness.face_detected)
        )
        if is_still:
            if self._still_since is None:
                self._still_since = timestamp
            unresponsive_dur = max(0.0, timestamp - self._still_since)
        else:
            self._still_since = None
            unresponsive_dur = 0.0

        # Score fusion
        score = 0.0
        reasons: List[str] = []

        if droop_dur >= self.t.head_droop_sec:
            score += 48.0
            reasons.append(f"Prolonged severe head droop ({droop_dur:.1f}s)")
        elif droop_dur >= 1.2:
            score += 18.0
            reasons.append(f"Head drooping detected ({droop_dur:.1f}s)")

        if posture_drop_ratio >= self.t.posture_drop_ratio:
            score += min(32.0, 18.0 + posture_drop_ratio * 80.0)
            reasons.append(f"Downward posture drop ({posture_drop_ratio * 100:.0f}% frame height)")

        if unresponsive_dur >= self.t.unresponsive_sec:
            score += 45.0
            reasons.append(f"Extended low motion / possible unresponsiveness ({unresponsive_dur:.1f}s)")
        elif unresponsive_dur >= 2.5:
            score += 15.0
            reasons.append(f"Low driver motion ({unresponsive_dur:.1f}s)")

        if face_lost_after_drop:
            score += 40.0
            reasons.append("Driver face disappeared after rapid downward posture drop")

        # Very conservative note for strong luminance shifts (never triggers emergency alone)
        if abs(luma_shift) >= 22.0 and drowsiness.face_detected:
            score += 5.0
            reasons.append(f"Notable facial brightness shift ({luma_shift:+.1f}% — check cabin lighting)")

        score = max(0.0, min(100.0, score))
        if score >= 78.0:
            status = "emergency_alert"
        elif score >= 45.0:
            status = "possible_distress"
        elif score >= 20.0:
            status = "watch"
        else:
            status = "normal"

        return DistressResult(
            score=score,
            status=status,
            engine=self._engine_name,
            head_droop_duration_sec=droop_dur,
            unresponsive_duration_sec=unresponsive_dur,
            motion_energy=smooth_motion,
            posture_drop_ratio=posture_drop_ratio,
            face_lost_after_drop=face_lost_after_drop,
            luminance_shift_pct=luma_shift,
            reasons=reasons,
            boxes=boxes,
            disclaimer=CARDIAC_DISTRESS_DISCLAIMER,
        )
