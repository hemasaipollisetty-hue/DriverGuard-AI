"""Unit tests for EAR/MAR geometry, head pose estimation, and drowsiness temporal logic."""

from __future__ import annotations

import unittest
import numpy as np

from backend.app.detectors.drowsiness import (
    MODEL_3D_POINTS,
    DrowsinessDetector,
    compute_ear,
    compute_mar,
    estimate_head_pose,
)


class TestDrowsinessDetector(unittest.TestCase):
    def test_ear_open_vs_closed(self):
        open_eye = [(0, 10), (4, 4), (8, 4), (12, 10), (8, 16), (4, 16)]
        closed_eye = [(0, 10), (4, 9.2), (8, 9.2), (12, 10), (8, 10.8), (4, 10.8)]
        open_ear = compute_ear(open_eye)
        closed_ear = compute_ear(closed_eye)
        self.assertGreater(open_ear, 0.45)
        self.assertLess(closed_ear, 0.20)

    def test_mar_neutral_vs_yawn(self):
        neutral = [(0, 20), (30, 20), (10, 19), (10, 21), (15, 19), (15, 21), (20, 19), (20, 21)]
        yawn = [(0, 20), (30, 20), (10, 8), (10, 32), (15, 7), (15, 33), (20, 8), (20, 32)]
        self.assertLess(compute_mar(neutral), 0.15)
        self.assertGreater(compute_mar(yawn), 0.70)

    def test_head_pose_returns_angles(self):
        # Simple centered projection approximation of canonical model points
        pts = np.array(
            [
                (320.0, 240.0),  # nose
                (320.0, 310.0),  # chin
                (275.0, 205.0),  # left eye corner
                (365.0, 205.0),  # right eye corner
                (290.0, 275.0),  # left mouth corner
                (350.0, 275.0),  # right mouth corner
            ],
            dtype=np.float64,
        )
        self.assertEqual(MODEL_3D_POINTS.shape, (6, 2) if False else (6, 3))
        pose = estimate_head_pose(pts, 640, 480)
        self.assertIsNotNone(pose)
        pitch, yaw, roll = pose
        self.assertTrue(-90.0 <= pitch <= 90.0)
        self.assertTrue(-90.0 <= yaw <= 90.0)
        self.assertTrue(-90.0 <= roll <= 90.0)

    def test_temporal_eye_closure_and_blink_count(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        # Normal blink (0.2s)
        det._update_temporal_metrics(1.0, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(1.2, eyes_closed=False, yawning=False)
        self.assertEqual(det._total_blinks, 1)

        # Prolonged closure (2.2s) -> triggers elevated score
        det._update_temporal_metrics(2.0, eyes_closed=True, yawning=False)
        dur, _, blink_rate, perclos = det._update_temporal_metrics(4.2, eyes_closed=True, yawning=False)
        self.assertAlmostEqual(dur, 2.2, places=2)
        score, status, reasons = det._score_metrics(dur, 0.0, blink_rate, perclos, 0.0, 0.0, 120.0)
        self.assertGreaterEqual(score, 35.0)
        self.assertIn(status, {"drowsy", "severe_drowsy"})
        self.assertTrue(any("eye closure" in r.lower() for r in reasons))

    def test_analyze_blank_frame_reports_no_face(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        res = det.analyze(frame, timestamp=1.0)
        self.assertFalse(res.face_detected)
        self.assertEqual(res.status, "no_face")
        self.assertEqual(res.score, 0.0)


if __name__ == "__main__":
    unittest.main()
