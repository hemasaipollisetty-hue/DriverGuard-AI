"""Unit tests for RiskEngine fusion, dominant-peak protection, and cooldown gating."""

from __future__ import annotations

import unittest

from backend.app.detectors.types import AlcoholResult, DistressResult, DrowsinessResult
from backend.app.risk_engine import RiskEngine


def _make_drowsy(score: float) -> DrowsinessResult:
    return DrowsinessResult(
        score=score, status="drowsy" if score >= 35 else "alert", engine="mediapipe_face_mesh",
        face_detected=True, ear=0.18 if score >= 35 else 0.29, left_ear=0.18, right_ear=0.18,
        mar=0.2, eyes_closed=score >= 35, eye_closure_duration_sec=2.0 if score >= 35 else 0.0,
        yawning=False, yawn_duration_sec=0.0, blink_count=3, blink_rate_per_min=10.0,
        perclos=0.3 if score >= 35 else 0.05, head_pitch=-10.0, head_yaw=0.0, head_roll=0.0,
        face_box=(0, 0, 100, 100), reasons=["Extended eye closure (2.0s)"] if score >= 35 else [],
    )


def _make_alcohol(score: float, status: str = "normal") -> AlcoholResult:
    return AlcoholResult(
        score=score, status=status, engine="yolo_custom", yolo_available=True, yolo_status="active_custom",
        model_name="alcohol_yolo11n.pt", containers_detected=[], container_persist_sec=1.0 if score >= 50 else 0.0,
        behavioral_sway_score=score, yaw_std_deg=12.0 if score >= 50 else 2.0, roll_std_deg=2.0,
        indicator_count=2 if status == "suspected_impairment_risk" else 0,
        reasons=["Multiple cues"] if status == "suspected_impairment_risk" else [],
    )


def _make_distress(score: float, status: str = "normal") -> DistressResult:
    return DistressResult(
        score=score, status=status, engine="opencv_posture_and_motion",
        head_droop_duration_sec=4.0 if score >= 50 else 0.0, unresponsive_duration_sec=6.0 if score >= 75 else 0.0,
        motion_energy=0.5, posture_drop_ratio=0.2 if score >= 50 else 0.0,
        face_lost_after_drop=False, luminance_shift_pct=0.0,
        reasons=["Prolonged head droop"] if score >= 50 else [],
    )


class TestRiskEngine(unittest.TestCase):
    def test_dominant_peak_prevents_critical_dilution(self):
        engine = RiskEngine()
        res = engine.evaluate(1.0, _make_drowsy(0.0), _make_alcohol(0.0), _make_distress(90.0, "emergency_alert"))
        self.assertGreaterEqual(res.overall_score, 80.0)
        self.assertEqual(res.primary_category, "cardiac_distress")
        self.assertEqual(len(res.triggers), 1)
        self.assertEqual(res.triggers[0].severity, "critical")

    def test_cooldown_prevents_alert_spam(self):
        engine = RiskEngine()
        first = engine.evaluate(10.0, _make_drowsy(70.0), _make_alcohol(0.0), _make_distress(0.0))
        second = engine.evaluate(12.0, _make_drowsy(70.0), _make_alcohol(0.0), _make_distress(0.0))
        third = engine.evaluate(30.0, _make_drowsy(70.0), _make_alcohol(0.0), _make_distress(0.0))
        self.assertEqual(len(first.triggers), 1)
        self.assertEqual(len(second.triggers), 0)
        self.assertEqual(len(third.triggers), 1)


if __name__ == "__main__":
    unittest.main()
