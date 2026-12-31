"""Unit tests for posture drop, prolonged head droop, and unresponsiveness detection."""

from __future__ import annotations

import unittest
import numpy as np

from backend.app.detectors.distress import CardiacDistressDetector
from backend.app.detectors.types import DrowsinessResult


def _drowsy_state(
    face_detected: bool = True,
    face_box=(180, 100, 300, 240),
    pitch: float = 0.0,
    eyes_closed: bool = False,
) -> DrowsinessResult:
    return DrowsinessResult(
        score=0.0,
        status="alert" if face_detected else "no_face",
        engine="mediapipe_face_mesh",
        face_detected=face_detected,
        ear=0.25,
        left_ear=0.25,
        right_ear=0.25,
        mar=0.15,
        eyes_closed=eyes_closed,
        eye_closure_duration_sec=0.0,
        yawning=False,
        yawn_duration_sec=0.0,
        blink_count=0,
        blink_rate_per_min=0.0,
        perclos=0.0,
        head_pitch=pitch,
        head_yaw=0.0,
        head_roll=0.0,
        face_box=face_box if face_detected else None,
    )


class _FakeLandmark:
    def __init__(self, y: float):
        self.y = y


class _FakePoseLandmarks:
    def __init__(self, nose_y: float, shoulder_y: float):
        lms = [_FakeLandmark(0.0) for _ in range(13)]
        lms[0] = _FakeLandmark(nose_y)
        lms[11] = _FakeLandmark(shoulder_y)
        lms[12] = _FakeLandmark(shoulder_y)
        self.landmark = lms


class _FakePoseResult:
    def __init__(self, nose_y: float | None, shoulder_y: float = 0.5):
        self.pose_landmarks = None if nose_y is None else _FakePoseLandmarks(nose_y, shoulder_y)


class _FakePose:
    def __init__(self, nose_y_sequence):
        self._seq = list(nose_y_sequence)
        self.calls = 0
        self.last_rgb_writeable = None
        self.last_rgb_ref = None

    def process(self, rgb):
        self.last_rgb_writeable = rgb.flags.writeable
        self.last_rgb_ref = rgb
        idx = min(self.calls, len(self._seq) - 1)
        self.calls += 1
        return _FakePoseResult(self._seq[idx])


class TestCardiacDistressDetector(unittest.TestCase):
    def _detector_with_pose(self, nose_y_seq, **kwargs):
        det = CardiacDistressDetector(enable_mediapipe=False, **kwargs)
        fake_pose = _FakePose(nose_y_seq)
        det._pose = fake_pose
        det._engine_name = "mediapipe_pose_and_motion"
        return det, fake_pose

    def test_prolonged_head_droop_and_stillness_triggers_distress(self):
        det = CardiacDistressDetector(enable_mediapipe=False)
        static_frame = np.full((480, 640, 3), 110, dtype=np.uint8)

        # Establish normal upright baseline
        for i in range(4):
            det.analyze(static_frame, timestamp=i * 0.5, drowsiness=_drowsy_state(face_box=(200, 100, 320, 220), pitch=0.0))

        # Sudden drop + severe pitch + prolonged stillness
        res = None
        for i in range(14):
            res = det.analyze(
                static_frame,
                timestamp=2.5 + i * 0.5,
                drowsiness=_drowsy_state(face_box=(200, 260, 320, 380), pitch=-30.0, eyes_closed=True),
            )
        self.assertIsNotNone(res)
        self.assertGreaterEqual(res.head_droop_duration_sec, 3.0)
        self.assertGreaterEqual(res.unresponsive_duration_sec, 5.0)
        self.assertEqual(res.status, "emergency_alert")
        self.assertIn("cannot diagnose a heart attack", res.disclaimer)

    def test_face_lost_after_posture_drop(self):
        det = CardiacDistressDetector(enable_mediapipe=False)
        frame = np.full((480, 640, 3), 90, dtype=np.uint8)
        det.analyze(frame, timestamp=0.0, drowsiness=_drowsy_state(face_box=(200, 100, 320, 220)))
        det.analyze(frame, timestamp=1.0, drowsiness=_drowsy_state(face_box=(200, 240, 320, 360)))
        # Face disappears for >2s after rapid drop
        det.analyze(frame, timestamp=1.5, drowsiness=_drowsy_state(face_detected=False))
        res = det.analyze(frame, timestamp=4.0, drowsiness=_drowsy_state(face_detected=False))
        self.assertTrue(res.face_lost_after_drop)
        self.assertGreaterEqual(res.score, 40.0)

    def test_pose_throttling_and_cache_reuse(self):
        # nose_y=0.52, shoulder_y=0.50 -> delta=+0.02 (drooping)
        det, pose = self._detector_with_pose([0.52, 0.30])
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)

        det.analyze(frame, timestamp=0.0, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 1)
        self.assertFalse(pose.last_rgb_writeable)

        # Within 0.40s interval -> reuses cached droop delta without calling Pose
        r1 = det.analyze(frame, timestamp=0.10, drowsiness=_drowsy_state(pitch=0.0))
        r2 = det.analyze(frame, timestamp=0.35, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 1)
        self.assertAlmostEqual(r1.head_droop_duration_sec, 0.10, places=2)
        self.assertAlmostEqual(r2.head_droop_duration_sec, 0.35, places=2)

        # At 0.45s (>= 0.40s interval) -> refreshes Pose and recovers upright (delta=-0.20)
        r3 = det.analyze(frame, timestamp=0.45, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 2)
        self.assertEqual(r3.head_droop_duration_sec, 0.0)

    def test_pose_cache_expiration_max_ttl(self):
        # Even if interval > TTL, cache MUST expire once age > 0.75s
        det, pose = self._detector_with_pose([0.52, 0.30], pose_interval_sec=2.0, pose_cache_ttl_sec=0.75)
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)

        det.analyze(frame, timestamp=0.0, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 1)

        # Within TTL (0.70s) -> cached
        det.analyze(frame, timestamp=0.70, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 1)

        # Past TTL (0.80s > 0.75s) -> must refresh fresh Pose result
        res = det.analyze(frame, timestamp=0.80, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 2)
        self.assertEqual(res.head_droop_duration_sec, 0.0)

    def test_pose_skipped_when_face_mesh_confirms_head_droop(self):
        det, pose = self._detector_with_pose([0.30])
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)

        det.analyze(frame, timestamp=0.0, drowsiness=_drowsy_state(pitch=-30.0))
        res = det.analyze(frame, timestamp=3.5, drowsiness=_drowsy_state(pitch=-30.0))
        self.assertEqual(pose.calls, 0)
        self.assertGreaterEqual(res.head_droop_duration_sec, 3.0)

    def test_pose_forced_when_face_missing_or_posture_drops(self):
        det, pose = self._detector_with_pose([0.30, 0.55, 0.55])
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)

        det.analyze(frame, timestamp=0.0, drowsiness=_drowsy_state(face_box=(200, 100, 320, 220), pitch=0.0))
        self.assertEqual(pose.calls, 1)

        # Inside 0.40s throttle window, but face disappears -> force fresh Pose
        det.analyze(frame, timestamp=0.10, drowsiness=_drowsy_state(face_detected=False))
        self.assertEqual(pose.calls, 2)

        # Inside 0.40s throttle window, but significant downward posture drop -> force fresh Pose
        det.analyze(frame, timestamp=0.20, drowsiness=_drowsy_state(face_box=(200, 250, 320, 370), pitch=0.0))
        self.assertEqual(pose.calls, 3)

    def test_pose_slow_fps_runs_every_frame(self):
        det, pose = self._detector_with_pose([0.30])
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)

        for i in range(4):
            det.analyze(frame, timestamp=float(i) * 1.0, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 4)

    def test_pose_backwards_timestamp_and_reset(self):
        det, pose = self._detector_with_pose([0.52, 0.30, 0.30])
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)

        det.analyze(frame, timestamp=10.0, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 1)

        # Backwards timestamp invalidates cache and forces refresh
        res = det.analyze(frame, timestamp=9.8, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 2)
        self.assertEqual(res.head_droop_duration_sec, 0.0)

        # Reset clears cached Pose value and timestamp
        det.reset()
        self.assertIsNone(det._last_nose_shoulder_delta)
        self.assertIsNone(det._last_pose_ts)
        det.analyze(frame, timestamp=9.9, drowsiness=_drowsy_state(pitch=0.0))
        self.assertEqual(pose.calls, 3)

    def test_shared_frame_rgb_is_reused(self):
        det, pose = self._detector_with_pose([0.30])
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)
        rgb = np.full((480, 640, 3), 100, dtype=np.uint8)
        rgb.flags.writeable = False

        det.analyze(frame, timestamp=0.0, drowsiness=_drowsy_state(pitch=0.0), frame_rgb=rgb)
        self.assertIs(pose.last_rgb_ref, rgb)


if __name__ == "__main__":
    unittest.main()
