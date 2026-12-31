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

# MediaPipe Face Mesh landmark indices
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
# Mouth outer/inner pairs for MAR: left(78), right(308), top1(13), bot1(14), top2(82), bot2(87), top3(312), bot3(317)
MOUTH_IDX = [78, 308, 13, 14, 82, 87, 312, 317]
# Head pose 2D landmark indices: nose tip, chin, left eye corner, right eye corner, left mouth, right mouth
POSE_IDX = [1, 152, 33, 263, 61, 291]

# Canonical 3D face model points (in mm, approximate human proportions)
MODEL_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.6, -12.5),      # Chin
        (-43.3, 32.7, -26.0),     # Left eye left corner
        (43.3, 32.7, -26.0),      # Right eye right corner
        (-28.9, -28.9, -24.1),    # Left mouth corner
        (28.9, -28.9, -24.1),     # Right mouth corner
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
    """Estimate (pitch, yaw, roll) in degrees using cv2.solvePnP."""
    if image_points_2d.shape != (6, 2):
        return None
    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [[focal_length, 0.0, center[0]], [0.0, focal_length, center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        MODEL_3D_POINTS,
        image_points_2d.astype(np.float64),
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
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

    # Clamp extreme numerical flips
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
        self._prev_eyes_closed: bool = False
        self._blink_timestamps: Deque[float] = deque()
        self._closure_history: Deque[Tuple[float, bool]] = deque()
        self._total_blinks: int = 0
        self._baseline_face_y: Optional[float] = None
        self._consecutive_eye_misses: int = 0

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
        self._prev_eyes_closed = False
        self._blink_timestamps.clear()
        self._closure_history.clear()
        self._total_blinks = 0
        self._baseline_face_y = None
        self._consecutive_eye_misses = 0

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
        # Track continuous eye closure
        if eyes_closed:
            if self._eye_closed_since is None:
                self._eye_closed_since = timestamp
            eye_closed_dur = max(0.0, timestamp - self._eye_closed_since)
        else:
            # Count completed blink if eyes reopened after a short closure (50ms..800ms)
            if self._prev_eyes_closed and self._eye_closed_since is not None:
                dur = timestamp - self._eye_closed_since
                if 0.05 <= dur <= 0.85:
                    self._total_blinks += 1
                    self._blink_timestamps.append(timestamp)
            self._eye_closed_since = None
            eye_closed_dur = 0.0

        self._prev_eyes_closed = eyes_closed

        # Rolling 60s blink window
        cutoff = timestamp - self.t.perclos_window_sec
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()

        self._closure_history.append((timestamp, eyes_closed))
        while self._closure_history and self._closure_history[0][0] < cutoff:
            self._closure_history.popleft()

        if self._closure_history:
            span = max(1.0, timestamp - self._closure_history[0][0])
            window_minutes = min(60.0, max(10.0, span)) / 60.0
            blink_rate = len(self._blink_timestamps) / window_minutes
            perclos = sum(1 for _, c in self._closure_history if c) / len(self._closure_history)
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

    def _score_metrics(
        self,
        eye_closed_dur: float,
        yawn_dur: float,
        blink_rate: float,
        perclos: float,
        head_pitch: Optional[float],
        head_yaw: Optional[float],
        brightness: float,
    ) -> Tuple[float, str, List[str]]:
        score = 0.0
        reasons: List[str] = []

        if brightness < 45.0:
            reasons.append("Low cabin lighting detected; accuracy may degrade.")

        # Prolonged eye closure (highest weight)
        if eye_closed_dur >= self.t.ear_severe_sec:
            score += 60.0
            reasons.append(f"Prolonged eye closure ({eye_closed_dur:.1f}s)")
        elif eye_closed_dur >= self.t.ear_consecutive_sec:
            ratio = (eye_closed_dur - self.t.ear_consecutive_sec) / max(
                0.1, self.t.ear_severe_sec - self.t.ear_consecutive_sec
            )
            score += 35.0 + 20.0 * min(1.0, ratio)
            reasons.append(f"Extended eye closure ({eye_closed_dur:.1f}s)")
        elif eye_closed_dur >= 0.45:
            score += 12.0

        # PERCLOS contribution
        if perclos >= self.t.perclos_warning_ratio and len(self._closure_history) >= 12:
            score += min(25.0, (perclos - self.t.perclos_warning_ratio) * 60.0 + 10.0)
            reasons.append(f"Elevated PERCLOS ({perclos * 100:.0f}% eyes closed)")

        # Yawning
        if yawn_dur >= self.t.yawn_consecutive_sec:
            score += 22.0
            reasons.append(f"Yawning detected ({yawn_dur:.1f}s)")

        # Abnormal blink frequency (only after collecting >= 20 samples)
        if len(self._closure_history) >= 20:
            if blink_rate < self.t.blink_low_rate_per_min:
                score += 10.0
                reasons.append(f"Low blink rate ({blink_rate:.1f}/min — staring/microsleep cue)")
            elif blink_rate > self.t.blink_high_rate_per_min:
                score += 12.0
                reasons.append(f"High blink rate ({blink_rate:.1f}/min — eye fatigue cue)")

        # Head pose nodding / turning
        if head_pitch is not None and head_pitch <= self.t.head_nod_pitch_deg:
            score += 22.0
            reasons.append(f"Downward head nod ({head_pitch:.1f}° pitch)")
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

        left_ear = compute_ear(left_eye)
        right_ear = compute_ear(right_eye)
        ear = (left_ear + right_ear) / 2.0
        mar = compute_mar(mouth)

        pose_pts = np.array([pt(i) for i in POSE_IDX], dtype=np.float64)
        pose = estimate_head_pose(pose_pts, w, h)
        head_pitch, head_yaw, head_roll = pose if pose is not None else (None, None, None)

        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
        x2, y2 = min(w, int(max(xs))), min(h, int(max(ys)))

        eyes_closed = ear < self.t.ear_closed_threshold
        yawning = mar > self.t.mar_yawn_threshold
        eye_closed_dur, yawn_dur, blink_rate, perclos = self._update_temporal_metrics(timestamp, eyes_closed, yawning)
        score, status, reasons = self._score_metrics(
            eye_closed_dur, yawn_dur, blink_rate, perclos, head_pitch, head_yaw, brightness
        )

        boxes = [BoundingBox(label="Driver Face", confidence=0.95, x1=x1, y1=y1, x2=x2, y2=y2, category="face")]
        landmarks_preview = [[int(x), int(y)] for x, y in (left_eye + right_eye + mouth)]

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
            face_box=(x1, y1, x2, y2),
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
            eye_closed_dur, yawn_dur, blink_rate, perclos, approx_pitch, approx_yaw, brightness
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
