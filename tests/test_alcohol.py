"""Unit tests for alcohol-risk detector multi-cue behavior and honesty guarantees."""

from __future__ import annotations

import unittest
from pathlib import Path
import numpy as np

from backend.app.detectors.alcohol import AlcoholRiskDetector
from backend.app.detectors.types import DrowsinessResult


def _mock_drowsy(yaw: float, roll: float = 0.0, score: float = 0.0, yawning: bool = False) -> DrowsinessResult:
    return DrowsinessResult(
        score=score,
        status="alert",
        engine="mediapipe_face_mesh",
        face_detected=True,
        ear=0.28,
        left_ear=0.28,
        right_ear=0.28,
        mar=0.20,
        eyes_closed=False,
        eye_closure_duration_sec=0.0,
        yawning=yawning,
        yawn_duration_sec=0.0,
        blink_count=5,
        blink_rate_per_min=15.0,
        perclos=0.05,
        head_pitch=0.0,
        head_yaw=yaw,
        head_roll=roll,
        face_box=(100, 100, 220, 220),
    )


class TestAlcoholRiskDetector(unittest.TestCase):
    def test_missing_weights_emits_no_fake_boxes_and_disclaimer(self):
        det = AlcoholRiskDetector(
            enable_yolo=True,
            custom_weights=Path("nonexistent_custom.pt"),
            fallback_weights=Path("nonexistent_coco.pt"),
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        res = det.analyze(frame, timestamp=1.0, drowsiness=_mock_drowsy(0.0))
        self.assertFalse(res.yolo_available)
        self.assertEqual(res.containers_detected, [])
        self.assertEqual(res.boxes, [])
        self.assertIn("cannot measure Blood Alcohol Concentration", res.disclaimer)

    def test_erratic_sway_increases_behavioral_score(self):
        det = AlcoholRiskDetector(enable_yolo=False)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        yaws = [-25, 25, -22, 24, -20, 26, -24, 22]
        rolls = [-14, 15, -13, 14, -15, 13, -12, 14]
        res = None
        for i, (y, r) in enumerate(zip(yaws, rolls)):
            res = det.analyze(frame, timestamp=float(i) * 0.5, drowsiness=_mock_drowsy(y, r))
        self.assertIsNotNone(res)
        self.assertGreater(res.yaw_std_deg, 15.0)
        self.assertGreater(res.behavioral_sway_score, 40.0)
        self.assertLessEqual(res.score, 50.0)  # Capped without active YOLO container detection


if __name__ == "__main__":
    unittest.main()
