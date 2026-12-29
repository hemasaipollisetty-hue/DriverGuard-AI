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


class TestCardiacDistressDetector(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
