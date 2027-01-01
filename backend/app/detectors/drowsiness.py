"""Drowsiness & sleep-deprivation detector.

Primary engine: MediaPipe Face Mesh (468+ landmarks)
  - 6-point Eye Aspect Ratio (EAR) for both eyes
  - 8-point Mouth Aspect Ratio (MAR) for yawning
  - 3D Head Pose Estimation (pitch, yaw, roll) via cv2.solvePnP
  - Blink frequency (rolling 60s window) & PERCLOS (% eye closure)

Fallback engine: OpenCV Haar Cascades (when MediaPipe is unavailable in the runtime,
e.g. Python 3.13 without a mediapipe wheel). Performs real face/eye/smile-region
computer vision analysis and explicitly reports `engine = "opencv_fallback"`.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.app.config import ThresholdConfig, settings
from backend.app.detectors.types import BoundingBox, DrowsinessResult

# MediaPipe Face Mesh landmark indices (all < 468, compatible with refine_landmarks=False)
# Note: image-left eye [33..144] corresponds to subject's anatomical RIGHT eye in MediaPipe topology;
# image-right eye [362..380] corresponds to subject's anatomical LEFT eye. Both use valid
# [outer/inner, upper1, upper2, inner/outer, lower2, lower1] ordering for 6-point EAR.
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
# Mouth outer/inner pairs for MAR: left(78), right(308), top1(13), bot1(14), top2(82), bot2(87), top3(312), bot3(317)
MOUTH_IDX = [78, 308, 13, 14, 82, 87, 312, 317]
# Head pose 2D landmark indices: nose tip, chin, left eye corner, right eye corner, left mouth, right mouth
POSE_IDX = [1, 152, 33, 263, 61, 291]

# Canonical 3D face model points (in mm) in OpenCV's RIGHT-HANDED camera frame:
#   +X = image right, +Y = image down, +Z = forward (away from camera)
# Earlier versions used Y-up/Z-back, forcing solvePnP into a 180° X-axis flip
# that produced ±180° raw pitch (clamped to -90.0° while sitting upright).
MODEL_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, 63.6, 12.5),        # Chin (below nose = +Y, slightly back = +Z)
        (-43.3, -32.7, 26.0),     # Image-left eye outer corner (landmark 33)
        (43.3, -32.7, 26.0),      # Image-right eye outer corner (landmark 263)
        (-28.9, 28.9, 24.1),      # Image-left mouth corner (landmark 61)
        (28.9, 28.9, 24.1),       # Image-right mouth corner (landmark 291)
    ],
    dtype=np.float64,
)


def compute_ear(eye_points: Sequence[Tuple[float, float]]) -> float:
    """Eye Aspect Ratio: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
    if len(eye_points) != 6:
        raise ValueError("EAR requires exactly 6 ordered eye landmarks.")
    p1, p2, p3, p4, p5, p6 = [np.asarray(pt, dtype=np.float64) for pt in eye_points]
    vertical_a = float(np.linalg.norm(p2 - p6))
    vertical_b = float(np.linalg.norm(p3 - p5))
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal < 1e-6:
        return 0.0
    return (vertical_a + vertical_b) / (2.0 * horizontal)


def compute_mar(mouth_points: Sequence[Tuple[float, float]]) -> float:
    """Mouth Aspect Ratio: average of 3 vertical inner-lip openings divided by mouth width."""
    if len(mouth_points) != 8:
        raise ValueError("MAR requires exactly 8 ordered mouth landmarks.")
    left, right, t1, b1, t2, b2, t3, b3 = [np.asarray(pt, dtype=np.float64) for pt in mouth_points]
    width = float(np.linalg.norm(left - right))
    if width < 1e-6:
        return 0.0
    v1 = float(np.linalg.norm(t1 - b1))
    v2 = float(np.linalg.norm(t2 - b2))
    v3 = float(np.linalg.norm(t3 - b3))
    return (v1 + v2 + v3) / (3.0 * width)


def estimate_head_pose(
    image_points_2d: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> Optional[Tuple[float, float, float]]:
    """Estimate (pitch, yaw, roll) in degrees using cv2.solvePnP.

    Sign convention (OpenCV right-handed camera coordinates):
      - Upright facing camera: pitch ≈ 0°, yaw ≈ 0°, roll ≈ 0°
      - Nodding head DOWN:     pitch < 0°
      - Tilting head UP:       pitch > 0°
      - Head yaw left/right:   negative / positive degrees
      - Head tilt roll:        degrees around Z axis
    """
    if image_points_2d.shape != (6, 2) or not np.all(np.isfinite(image_points_2d)):
        return None
    if frame_width <= 0 or frame_height <= 0:
        return None

    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [[focal_length, 0.0, center[0]], [0.0, focal_length, center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # Seed extrinsic guess upright & in front of camera to prevent 180° flip solutions
    rvec_init = np.zeros((3, 1), dtype=np.float64)
    tvec_init = np.array([[0.0], [0.0], [max(250.0, float(frame_width) * 0.8)]], dtype=np.float64)

    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_3D_POINTS,
        image_points_2d.astype(np.float64),
        camera_matrix,
        dist_coeffs,
        rvec=rvec_init,
        tvec=tvec_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None
    if not (np.all(np.isfinite(rotation_vector)) and np.all(np.isfinite(translation_vector))):
        return None
    # Reject degenerate behind-camera solutions
    if float(translation_vector[2, 0]) <= 0.0:
        return None

    rmat, _ = cv2.Rodrigues(rotation_vector)
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = 0.0

    if not (math.isfinite(pitch) and math.isfinite(yaw) and math.isfinite(roll)):
        return None

    # Reject inverted/flipped solutions (chin below nose & eyes above nose cannot have |pitch| > 85°)
    nose_y = float(image_points_2d[0, 1])
    chin_y = float(image_points_2d[1, 1])
    eyes_y = (float(image_points_2d[2, 1]) + float(image_points_2d[3, 1])) / 2.0
    if chin_y > nose_y > eyes_y and abs(pitch) > 85.0:
        return None

    # Clamp extreme numerical angles safely
    return (
        max(-90.0, min(90.0, pitch)),
        max(-90.0, min(90.0, yaw)),
        max(-90.0, min(90.0, roll)),
    )


class DrowsinessDetector:
    """Stateful per-session drowsiness detector with temporal filtering."""

    def __init__(self, thresholds: Optional[ThresholdConfig] = None, enable_mediapipe: Optional[bool] = None):
        self.t = thresholds or settings.thresholds
        self.use_mediapipe = False
        self._face_mesh = None
        self._engine_name = "opencv_fallback"

        should_try_mp = settings.enable_mediapipe if enable_mediapipe is None else enable_mediapipe
        if should_try_mp:
            self._init_mediapipe()

        # OpenCV Haar cascades for real fallback detection
        cascade_dir = cv2.data.haarcascades
        self._face_cascade = cv2.CascadeClassifier(cascade_dir + "haarcascade_frontalface_default.xml")
        self._eye_cascade = cv2.CascadeClassifier(cascade_dir + "haarcascade_eye_tree_eyeglasses.xml")
        if self._eye_cascade.empty():
            self._eye_cascade = cv2.CascadeClassifier(cascade_dir + "haarcascade_eye.xml")

        # Temporal state
        self._eye_closed_since: Optional[float] = None
        self._yawn_since: Optional[float] = None
        self._nod_since: Optional[float] = None
        self._prev_eyes_closed: bool = False
        self._last_frame_ts: Optional[float] = None
        self._blink_timestamps: Deque[float] = deque()
        self._prolonged_closure_timestamps: Deque[float] = deque()
        self._current_closure_counted: bool = False
        self._closure_history: Deque[Tuple[float, bool, bool]] = deque()  # (ts, closed, after_gap)
        self._next_sample_after_gap: bool = False
        self._total_blinks: int = 0
        self._baseline_face_y: Optional[float] = None
        self._consecutive_eye_misses: int = 0

        # Temporal smoothing (EMA) state
        self._smooth_ear: Optional[float] = None
        self._smooth_mar: Optional[float] = None
        self._smooth_pitch: Optional[float] = None
        self._smooth_yaw: Optional[float] = None
        self._smooth_roll: Optional[float] = None

        # Per-driver open-eye EAR baseline calibration (prevents false alerts for narrow eyes / camera angles)
        self._ear_calibration_samples: List[float] = []
        self._baseline_open_ear: Optional[float] = None
        self._ear_calibration_max_samples: int = 12
        self._ear_calibration_min_samples: int = 4
        self._ear_calibration_min_valid: float = 0.15
        self._ear_close_ratio: float = 0.72
        self._ear_close_floor: float = 0.11
        self._ear_hysteresis_ratio: float = 1.12
        self._ear_asymmetry_ignore_diff: float = 0.10

        # Neutral upright head-pose calibration (collected at monitoring start)
        self._calibration_samples: List[Tuple[float, float, float]] = []
        self._pose_offset: Optional[Tuple[float, float, float]] = None
        self._calibration_max_samples: int = 8
        self._calibration_min_samples: int = 3

        # Reliability & temporal gating constants
        self._max_frame_gap_sec: float = 1.5
        self._nod_consecutive_sec: float = 1.0
        self._min_reliable_brightness: float = 25.0
        self._min_perclos_window_sec: float = 8.0
        self._min_blink_window_sec: float = 20.0

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp  # type: ignore

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.use_mediapipe = True
                self._engine_name = "mediapipe_face_mesh"
        except Exception:
            self.use_mediapipe = False
            self._face_mesh = None
            self._engine_name = "opencv_fallback"

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def reset(self) -> None:
        self._eye_closed_since = None
        self._yawn_since = None
        self._nod_since = None
        self._prev_eyes_closed = False
        self._last_frame_ts = None
        self._blink_timestamps.clear()
        self._prolonged_closure_timestamps.clear()
        self._current_closure_counted = False
        self._closure_history.clear()
        self._next_sample_after_gap = False
        self._total_blinks = 0
        self._baseline_face_y = None
        self._consecutive_eye_misses = 0
        self._smooth_ear = None
        self._smooth_mar = None
        self._smooth_pitch = None
        self._smooth_yaw = None
        self._smooth_roll = None
        self._ear_calibration_samples.clear()
        self._baseline_open_ear = None
        self._calibration_samples.clear()
        self._pose_offset = None

    def _clear_active_streaks(self) -> None:
        """Reset transient closure/yawn/nod timers when tracking is interrupted."""
        self._eye_closed_since = None
        self._yawn_since = None
        self._nod_since = None
        self._prev_eyes_closed = False
        self._current_closure_counted = False
        self._last_frame_ts = None
        self._next_sample_after_gap = True

    @staticmethod
    def _ema(prev: Optional[float], value: float, alpha: float) -> float:
        if prev is None:
            return value
        return alpha * value + (1.0 - alpha) * prev

    def _effective_ear_thresholds(self) -> Tuple[float, float]:
        """Return (close_threshold, reopen_threshold) personalized to the driver's open-eye baseline.

        Never lowers the global configured threshold for wide-eyed drivers, and uses a
        safety floor so genuinely closed eyes remain detectable.
        """
        if self._baseline_open_ear is None:
            close_t = self.t.ear_closed_threshold
        else:
            personal_close = max(self._ear_close_floor, self._baseline_open_ear * self._ear_close_ratio)
            close_t = min(self.t.ear_closed_threshold, personal_close)
        reopen_t = min(self.t.ear_closed_threshold, close_t * self._ear_hysteresis_ratio)
        return close_t, max(close_t, reopen_t)

    def _classify_eyes_closed(
        self,
        ear: float,
        left_ear: float,
        right_ear: float,
        *,
        head_pitch: Optional[float],
        head_yaw: Optional[float],
        brightness: float,
    ) -> bool:
        """Classify bilateral eye closure using per-driver open-eye baseline, hysteresis, and asymmetry guard."""
        forward_facing = (
            (head_pitch is None or abs(head_pitch) <= 22.0)
            and (head_yaw is None or abs(head_yaw) <= 22.0)
        )

        # Collect open-eye baseline samples only on reliable, forward-facing, lit frames
        # and NEVER calibrate on shut eyes (ear < _ear_calibration_min_valid).
        if (
            len(self._ear_calibration_samples) < self._ear_calibration_max_samples
            and forward_facing
            and brightness >= 35.0
            and ear >= self._ear_calibration_min_valid
            and abs(left_ear - right_ear) <= self._ear_asymmetry_ignore_diff
        ):
            self._ear_calibration_samples.append(ear)
            if len(self._ear_calibration_samples) >= self._ear_calibration_min_samples:
                # 75th percentile ignores accidental blinks during initial calibration
                self._baseline_open_ear = float(np.percentile(self._ear_calibration_samples, 75))

        # During the first 3 calibration frames with plausible open eyes, avoid falsely starting a closure streak
        if (
            self._baseline_open_ear is None
            and len(self._ear_calibration_samples) > 0
            and forward_facing
            and brightness >= 35.0
            and ear >= self._ear_calibration_min_valid
        ):
            return False

        # Ignore unilateral occlusion / wink / strong side shadow when the other eye is clearly open
        ref_open = self._baseline_open_ear if self._baseline_open_ear is not None else 0.26
        if (
            abs(left_ear - right_ear) > self._ear_asymmetry_ignore_diff
            and max(left_ear, right_ear) >= max(self._ear_calibration_min_valid, ref_open * 0.85)
        ):
            return False

        close_thresh, reopen_thresh = self._effective_ear_thresholds()
        if self._prev_eyes_closed:
            # Hysteresis: stay closed until eyes clearly reopen above reopen_thresh
            return ear < reopen_thresh
        return ear < close_thresh

    def _calibrate_and_smooth_pose(
        self,
        raw_pose: Optional[Tuple[float, float, float]],
        *,
        eyes_closed: bool,
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if raw_pose is None:
            return None, None, None
        raw_pitch, raw_yaw, raw_roll = raw_pose

        just_calibrated = False
        # Collect initial natural upright position as neutral reference while eyes are open
        if (
            not eyes_closed
            and len(self._calibration_samples) < self._calibration_max_samples
            and abs(raw_pitch) <= 28.0
            and abs(raw_yaw) <= 25.0
            and abs(raw_roll) <= 25.0
        ):
            was_calibrated = self._pose_offset is not None
            self._calibration_samples.append((raw_pitch, raw_yaw, raw_roll))
            if len(self._calibration_samples) >= self._calibration_min_samples:
                arr = np.asarray(self._calibration_samples, dtype=np.float64)
                med = np.median(arr, axis=0)
                self._pose_offset = (float(med[0]), float(med[1]), float(med[2]))
                just_calibrated = not was_calibrated

        if self._pose_offset is not None:
            cal_pitch = max(-90.0, min(90.0, raw_pitch - self._pose_offset[0]))
            cal_yaw = max(-90.0, min(90.0, raw_yaw - self._pose_offset[1]))
            cal_roll = max(-90.0, min(90.0, raw_roll - self._pose_offset[2]))
        else:
            cal_pitch, cal_yaw, cal_roll = raw_pitch, raw_yaw, raw_roll

        # Smooth calibrated pose to suppress single-frame landmark jitter;
        # snap cleanly on the frame initial calibration locks in.
        if just_calibrated:
            self._smooth_pitch = cal_pitch
            self._smooth_yaw = cal_yaw
            self._smooth_roll = cal_roll
        else:
            self._smooth_pitch = self._ema(self._smooth_pitch, cal_pitch, alpha=0.35)
            self._smooth_yaw = self._ema(self._smooth_yaw, cal_yaw, alpha=0.35)
            self._smooth_roll = self._ema(self._smooth_roll, cal_roll, alpha=0.35)
        return self._smooth_pitch, self._smooth_yaw, self._smooth_roll

    def _landmarks_reliable(
        self,
        left_eye: Sequence[Tuple[float, float]],
        right_eye: Sequence[Tuple[float, float]],
        mouth: Sequence[Tuple[float, float]],
        face_box: Tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
        brightness: float,
    ) -> Tuple[bool, str]:
        if brightness < self._min_reliable_brightness:
            return False, "Lighting too dark for reliable eye/landmark tracking"
        x1, y1, x2, y2 = face_box
        if (x2 - x1) < 48 or (y2 - y1) < 48:
            return False, "Face too small or far from camera for reliable tracking"

        # Verify eye and mouth horizontal spans are non-degenerate
        left_eye_w = float(np.linalg.norm(np.asarray(left_eye[0]) - np.asarray(left_eye[3])))
        right_eye_w = float(np.linalg.norm(np.asarray(right_eye[0]) - np.asarray(right_eye[3])))
        mouth_w = float(np.linalg.norm(np.asarray(mouth[0]) - np.asarray(mouth[1])))
        if left_eye_w < 6.0 or right_eye_w < 6.0 or mouth_w < 10.0:
            return False, "Eye or mouth landmarks unreliable"

        # Ensure key eye/mouth points lie reasonably within frame bounds
        margin_x = frame_width * 0.05
        margin_y = frame_height * 0.05
        for px, py in (*left_eye, *right_eye, *mouth):
            if not (math.isfinite(px) and math.isfinite(py)):
                return False, "Invalid landmark coordinates"
            if px < -margin_x or px > frame_width + margin_x or py < -margin_y or py > frame_height + margin_y:
                return False, "Face partially outside camera frame"

        return True, ""

    def close(self) -> None:
        if self._face_mesh is not None:
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None

    def _update_temporal_metrics(
        self, timestamp: float, eyes_closed: bool, yawning: bool
    ) -> Tuple[float, float, float, float]:
        # Reset active closure/yawn timers if timestamps jump backwards or stall past max gap
        if self._last_frame_ts is not None:
            gap = timestamp - self._last_frame_ts
            if gap < 0.0 or gap > self._max_frame_gap_sec:
                self._eye_closed_since = None
                self._yawn_since = None
                self._nod_since = None
                self._prev_eyes_closed = False
                self._current_closure_counted = False
        self._last_frame_ts = timestamp

        # Track continuous eye closure
        if eyes_closed:
            if self._eye_closed_since is None:
                self._eye_closed_since = timestamp
                self._current_closure_counted = False
            eye_closed_dur = max(0.0, timestamp - self._eye_closed_since)
            if eye_closed_dur >= self.t.ear_consecutive_sec and not self._current_closure_counted:
                self._prolonged_closure_timestamps.append(timestamp)
                self._current_closure_counted = True
        else:
            # Count completed blink if eyes reopened after a normal short closure (50ms..850ms)
            if self._prev_eyes_closed and self._eye_closed_since is not None:
                dur = timestamp - self._eye_closed_since
                if 0.05 <= dur <= 0.85:
                    self._total_blinks += 1
                    self._blink_timestamps.append(timestamp)
            self._eye_closed_since = None
            self._current_closure_counted = False
            eye_closed_dur = 0.0

        self._prev_eyes_closed = eyes_closed

        # Rolling 60s window cleanup
        cutoff = timestamp - self.t.perclos_window_sec
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()
        while self._prolonged_closure_timestamps and self._prolonged_closure_timestamps[0] < cutoff:
            self._prolonged_closure_timestamps.popleft()

        after_gap = self._next_sample_after_gap
        self._next_sample_after_gap = False
        self._closure_history.append((timestamp, eyes_closed, after_gap))
        while self._closure_history and self._closure_history[0][0] < cutoff:
            self._closure_history.popleft()

        # True TIME-WEIGHTED PERCLOS: closed-eye duration / total observed duration
        # Skip intervals crossing a tracking interruption / face-loss gap.
        if len(self._closure_history) >= 2:
            closed_time = 0.0
            total_time = 0.0
            prev_ts, prev_closed, _ = self._closure_history[0]
            for cur_ts, cur_closed, cur_after_gap in list(self._closure_history)[1:]:
                dt = cur_ts - prev_ts
                if (not cur_after_gap) and (0.0 < dt <= self._max_frame_gap_sec):
                    total_time += dt
                    if prev_closed:
                        closed_time += dt
                prev_ts, prev_closed = cur_ts, cur_closed
            perclos = (closed_time / total_time) if total_time > 0.0 else 0.0
            span = max(1.0, total_time)
            window_minutes = min(60.0, max(10.0, span)) / 60.0
            blink_rate = len(self._blink_timestamps) / window_minutes
        else:
            blink_rate = 0.0
            perclos = 0.0

        # Continuous yawn duration
        if yawning:
            if self._yawn_since is None:
                self._yawn_since = timestamp
            yawn_dur = max(0.0, timestamp - self._yawn_since)
        else:
            self._yawn_since = None
            yawn_dur = 0.0

        return eye_closed_dur, yawn_dur, blink_rate, perclos

    def _window_observed_span(self) -> float:
        if len(self._closure_history) < 2:
            return 0.0
        return max(0.0, self._closure_history[-1][0] - self._closure_history[0][0])

    def _score_metrics(
        self,
        eye_closed_dur: float,
        yawn_dur: float,
        blink_rate: float,
        perclos: float,
        head_pitch: Optional[float],
        head_yaw: Optional[float],
        brightness: float,
        *,
        timestamp: Optional[float] = None,
        nod_dur: Optional[float] = None,
    ) -> Tuple[float, str, List[str]]:
        score = 0.0
        reasons: List[str] = []

        if brightness < 45.0:
            reasons.append("Low cabin lighting detected; accuracy may degrade.")

        # Eye closure classification: normal blink -> brief closure -> prolonged -> severe
        if eye_closed_dur >= self.t.ear_severe_sec:
            score += 62.0
            reasons.append(f"Prolonged eye closure ({eye_closed_dur:.1f}s)")
        elif eye_closed_dur >= self.t.ear_consecutive_sec:
            ratio = (eye_closed_dur - self.t.ear_consecutive_sec) / max(
                0.1, self.t.ear_severe_sec - self.t.ear_consecutive_sec
            )
            score += 38.0 + 18.0 * min(1.0, ratio)
            reasons.append(f"Extended eye closure ({eye_closed_dur:.1f}s)")
        elif eye_closed_dur >= 0.85:
            score += 10.0
            reasons.append(f"Brief eye closure ({eye_closed_dur:.1f}s)")

        # Repeated prolonged eye closures within the rolling 60s window
        repeated_count = len(self._prolonged_closure_timestamps)
        if repeated_count >= 2:
            score += min(20.0, 10.0 + (repeated_count - 2) * 5.0)
            reasons.append(f"Repeated prolonged eye closures ({repeated_count} in 60s)")

        # PERCLOS contribution (only after sufficient observed time so startup blinks don't skew)
        window_span = self._window_observed_span()
        if (
            perclos >= self.t.perclos_warning_ratio
            and len(self._closure_history) >= 12
            and window_span >= self._min_perclos_window_sec
        ):
            score += min(25.0, (perclos - self.t.perclos_warning_ratio) * 60.0 + 10.0)
            reasons.append(f"Elevated PERCLOS ({perclos * 100:.0f}% time eyes closed)")

        # Yawning
        if yawn_dur >= self.t.yawn_consecutive_sec:
            score += 22.0
            reasons.append(f"Yawning detected ({yawn_dur:.1f}s)")

        # Abnormal blink frequency (only after collecting at least 20s of history)
        if len(self._closure_history) >= 20 and window_span >= self._min_blink_window_sec:
            if blink_rate < self.t.blink_low_rate_per_min:
                score += 10.0
                reasons.append(f"Low blink rate ({blink_rate:.1f}/min — staring/microsleep cue)")
            elif blink_rate > self.t.blink_high_rate_per_min:
                score += 12.0
                reasons.append(f"High blink rate ({blink_rate:.1f}/min — eye fatigue cue)")

        # Sustained downward head nod (ignore brief glances down)
        is_nodding = head_pitch is not None and head_pitch <= self.t.head_nod_pitch_deg
        if nod_dur is None and timestamp is not None:
            if is_nodding:
                if self._nod_since is None:
                    self._nod_since = timestamp
                nod_dur = max(0.0, timestamp - self._nod_since)
            else:
                self._nod_since = None
                nod_dur = 0.0
        effective_nod_dur = nod_dur if nod_dur is not None else (self._nod_consecutive_sec if is_nodding else 0.0)
        if is_nodding and effective_nod_dur >= self._nod_consecutive_sec:
            score += 22.0
            reasons.append(f"Sustained downward head nod ({head_pitch:.1f}° pitch, {effective_nod_dur:.1f}s)")

        if head_yaw is not None and abs(head_yaw) >= self.t.head_turn_yaw_deg:
            score += 12.0
            reasons.append(f"Head turned off-road ({head_yaw:.1f}° yaw)")

        score = max(0.0, min(100.0, score))
        if score >= 70.0:
            status = "severe_drowsy"
        elif score >= 35.0:
            status = "drowsy"
        else:
            status = "alert"
        return score, status, reasons

    def _analyze_with_mediapipe(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        brightness: float,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> DrowsinessResult:
        h, w = frame_bgr.shape[:2]
        if frame_rgb is not None:
            rgb = frame_rgb
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            self._clear_active_streaks()
            return DrowsinessResult(
                score=0.0,
                status="no_face",
                engine=self._engine_name,
                face_detected=False,
                ear=None,
                left_ear=None,
                right_ear=None,
                mar=None,
                eyes_closed=False,
                eye_closure_duration_sec=0.0,
                yawning=False,
                yawn_duration_sec=0.0,
                blink_count=self._total_blinks,
                blink_rate_per_min=0.0,
                perclos=0.0,
                head_pitch=None,
                head_yaw=None,
                head_roll=None,
                face_box=None,
                reasons=["Driver face not visible in frame"],
                brightness=brightness,
            )

        lm = results.multi_face_landmarks[0].landmark

        def pt(idx: int) -> Tuple[float, float]:
            return (lm[idx].x * w, lm[idx].y * h)

        left_eye = [pt(i) for i in LEFT_EYE_IDX]
        right_eye = [pt(i) for i in RIGHT_EYE_IDX]
        mouth = [pt(i) for i in MOUTH_IDX]

        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
        x2, y2 = min(w, int(max(xs))), min(h, int(max(ys)))
        face_box = (x1, y1, x2, y2)

        boxes = [BoundingBox(label="Driver Face", confidence=0.95, x1=x1, y1=y1, x2=x2, y2=y2, category="face")]
        landmarks_preview = [[int(x), int(y)] for x, y in (left_eye + right_eye + mouth)]

        reliable, reliability_reason = self._landmarks_reliable(
            left_eye, right_eye, mouth, face_box, w, h, brightness
        )
        if not reliable:
            self._clear_active_streaks()
            return DrowsinessResult(
                score=0.0,
                status="alert",
                engine=self._engine_name,
                face_detected=True,
                ear=None,
                left_ear=None,
                right_ear=None,
                mar=None,
                eyes_closed=False,
                eye_closure_duration_sec=0.0,
                yawning=False,
                yawn_duration_sec=0.0,
                blink_count=self._total_blinks,
                blink_rate_per_min=0.0,
                perclos=0.0,
                head_pitch=None,
                head_yaw=None,
                head_roll=None,
                face_box=face_box,
                reasons=[reliability_reason],
                boxes=boxes,
                landmarks_preview=landmarks_preview,
                brightness=brightness,
            )

        raw_left_ear = compute_ear(left_eye)
        raw_right_ear = compute_ear(right_eye)
        raw_ear = (raw_left_ear + raw_right_ear) / 2.0
        raw_mar = compute_mar(mouth)

        # Responsive EMA smoothing suppresses single-frame jitter without erasing real blinks
        self._smooth_ear = self._ema(self._smooth_ear, raw_ear, alpha=0.70)
        self._smooth_mar = self._ema(self._smooth_mar, raw_mar, alpha=0.55)
        ear = self._smooth_ear
        mar = self._smooth_mar
        left_ear = raw_left_ear
        right_ear = raw_right_ear

        # Compute calibrated head pose before EAR baseline classification so calibration
        # only samples forward-facing upright frames (never steep downward gazes).
        pose_pts = np.array([pt(i) for i in POSE_IDX], dtype=np.float64)
        raw_pose = estimate_head_pose(pose_pts, w, h)
        if self._baseline_open_ear is None:
            provisional_closed = ear < self._ear_calibration_min_valid
        else:
            provisional_closed = ear < self._effective_ear_thresholds()[0]
        head_pitch, head_yaw, head_roll = self._calibrate_and_smooth_pose(raw_pose, eyes_closed=provisional_closed)

        eyes_closed = self._classify_eyes_closed(
            ear,
            left_ear,
            right_ear,
            head_pitch=head_pitch,
            head_yaw=head_yaw,
            brightness=brightness,
        )
        yawning = mar > self.t.mar_yawn_threshold

        eye_closed_dur, yawn_dur, blink_rate, perclos = self._update_temporal_metrics(timestamp, eyes_closed, yawning)
        score, status, reasons = self._score_metrics(
            eye_closed_dur,
            yawn_dur,
            blink_rate,
            perclos,
            head_pitch,
            head_yaw,
            brightness,
            timestamp=timestamp,
        )

        return DrowsinessResult(
            score=score,
            status=status,
            engine=self._engine_name,
            face_detected=True,
            ear=ear,
            left_ear=left_ear,
            right_ear=right_ear,
            mar=mar,
            eyes_closed=eyes_closed,
            eye_closure_duration_sec=eye_closed_dur,
            yawning=yawning,
            yawn_duration_sec=yawn_dur,
            blink_count=self._total_blinks,
            blink_rate_per_min=blink_rate,
            perclos=perclos,
            head_pitch=head_pitch,
            head_yaw=head_yaw,
            head_roll=head_roll,
            face_box=face_box,
            reasons=reasons,
            boxes=boxes,
            landmarks_preview=landmarks_preview,
            brightness=brightness,
        )

    def _analyze_with_opencv_fallback(
        self, frame_bgr: np.ndarray, timestamp: float, brightness: float
    ) -> DrowsinessResult:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)

        faces = self._face_cascade.detectMultiScale(eq, scaleFactor=1.15, minNeighbors=5, minSize=(64, 64))
        if len(faces) == 0:
            self._clear_active_streaks()
            return DrowsinessResult(
                score=0.0,
                status="no_face",
                engine=self._engine_name,
                face_detected=False,
                ear=None,
                left_ear=None,
                right_ear=None,
                mar=None,
                eyes_closed=False,
                eye_closure_duration_sec=0.0,
                yawning=False,
                yawn_duration_sec=0.0,
                blink_count=self._total_blinks,
                blink_rate_per_min=0.0,
                perclos=0.0,
                head_pitch=None,
                head_yaw=None,
                head_roll=None,
                face_box=None,
                reasons=["Driver face not detected in frame (OpenCV fallback)"],
                brightness=brightness,
            )

        # Pick largest face (closest to camera = driver)
        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        x1, y1, x2, y2 = int(fx), int(fy), int(fx + fw), int(fy + fh)

        # Upper face ROI for eye detection
        upper_roi = eq[y1 : y1 + int(fh * 0.58), x1:x2]
        eyes = self._eye_cascade.detectMultiScale(upper_roi, scaleFactor=1.1, minNeighbors=4, minSize=(18, 18))

        boxes = [BoundingBox(label="Driver Face (CV)", confidence=0.80, x1=x1, y1=y1, x2=x2, y2=y2, category="face")]
        for ex, ey, ew, eh in eyes[:2]:
            boxes.append(
                BoundingBox(
                    label="Open Eye",
                    confidence=0.72,
                    x1=x1 + int(ex),
                    y1=y1 + int(ey),
                    x2=x1 + int(ex + ew),
                    y2=y1 + int(ey + eh),
                    category="eye",
                )
            )

        # Approximate open/closed state from real eye detection count + hysteresis
        if len(eyes) == 0:
            self._consecutive_eye_misses += 1
        else:
            self._consecutive_eye_misses = 0
        eyes_closed = self._consecutive_eye_misses >= 2

        # Approximate vertical head tilt via centroid displacement vs baseline
        face_center_y = (y1 + y2) / (2.0 * max(1, h))
        if self._baseline_face_y is None:
            self._baseline_face_y = face_center_y
        else:
            # Slow EMA baseline adaptation when eyes are open
            if not eyes_closed:
                self._baseline_face_y = 0.98 * self._baseline_face_y + 0.02 * face_center_y

        rel_drop = face_center_y - self._baseline_face_y
        approx_pitch = -rel_drop * 110.0  # Heuristic deg mapping from normalized vertical drop
        face_center_x = (x1 + x2) / (2.0 * max(1, w))
        approx_yaw = (face_center_x - 0.5) * 90.0

        # Mouth dark-region vertical openness proxy inside lower third of face
        mouth_roi = gray[y1 + int(fh * 0.68) : y1 + int(fh * 0.95), x1 + int(fw * 0.25) : x1 + int(fw * 0.75)]
        yawning = False
        approx_mar: Optional[float] = None
        if mouth_roi.size > 0:
            dark_thresh = float(np.percentile(mouth_roi, 18))
            dark_mask = mouth_roi <= min(65.0, dark_thresh)
            dark_ratio = float(np.mean(dark_mask))
            # Scale roughly into MAR-like ratio for UI visibility
            approx_mar = min(1.0, dark_ratio * 2.1)
            yawning = dark_ratio > 0.29

        eye_closed_dur, yawn_dur, blink_rate, perclos = self._update_temporal_metrics(timestamp, eyes_closed, yawning)
        score, status, reasons = self._score_metrics(
            eye_closed_dur, yawn_dur, blink_rate, perclos, approx_pitch, approx_yaw, brightness, timestamp=timestamp
        )
        reasons.append("Running OpenCV fallback (install MediaPipe on Python 3.10–3.12 for 468-pt EAR/MAR/PnP).")

        return DrowsinessResult(
            score=score,
            status=status,
            engine=self._engine_name,
            face_detected=True,
            ear=None,  # Honestly None: Haar fallback does not compute 6-point EAR
            left_ear=None,
            right_ear=None,
            mar=approx_mar,
            eyes_closed=eyes_closed,
            eye_closure_duration_sec=eye_closed_dur,
            yawning=yawning,
            yawn_duration_sec=yawn_dur,
            blink_count=self._total_blinks,
            blink_rate_per_min=blink_rate,
            perclos=perclos,
            head_pitch=approx_pitch,
            head_yaw=approx_yaw,
            head_roll=0.0,
            face_box=(x1, y1, x2, y2),
            reasons=reasons,
            boxes=boxes,
            brightness=brightness,
        )

    def analyze(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        *,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> DrowsinessResult:
        """Analyze one BGR video frame and update temporal state."""
        gray_mean = float(np.mean(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)))
        if self.use_mediapipe and self._face_mesh is not None:
            return self._analyze_with_mediapipe(frame_bgr, timestamp, gray_mean, frame_rgb=frame_rgb)
        return self._analyze_with_opencv_fallback(frame_bgr, timestamp, gray_mean)
