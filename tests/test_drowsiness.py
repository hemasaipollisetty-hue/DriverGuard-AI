"""Unit tests for EAR/MAR geometry, head pose estimation, and drowsiness temporal logic."""

from __future__ import annotations

import unittest
import cv2
import numpy as np

from backend.app.detectors.drowsiness import (
    MODEL_3D_POINTS,
    DrowsinessDetector,
    compute_ear,
    compute_mar,
    estimate_head_pose,
)


def _project_pose(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0, w: int = 640, h: int = 480):
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    rvec, _ = cv2.Rodrigues(R)
    tvec = np.array([[0.0], [0.0], [500.0]])
    f = float(w)
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
    proj, _ = cv2.projectPoints(MODEL_3D_POINTS, rvec, tvec, K, np.zeros((4, 1)))
    return proj.reshape(-1, 2)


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

    def test_head_pose_upright_down_and_up(self):
        self.assertEqual(MODEL_3D_POINTS.shape, (6, 3))
        upright = estimate_head_pose(_project_pose(0.0, 0.0, 0.0), 640, 480)
        self.assertIsNotNone(upright)
        self.assertAlmostEqual(upright[0], 0.0, delta=1.5)
        self.assertAlmostEqual(upright[1], 0.0, delta=1.5)
        self.assertAlmostEqual(upright[2], 0.0, delta=1.5)

        down = estimate_head_pose(_project_pose(-25.0, 0.0, 0.0), 640, 480)
        self.assertIsNotNone(down)
        self.assertAlmostEqual(down[0], -25.0, delta=2.0)

        up = estimate_head_pose(_project_pose(25.0, 0.0, 0.0), 640, 480)
        self.assertIsNotNone(up)
        self.assertAlmostEqual(up[0], 25.0, delta=2.0)

        turned = estimate_head_pose(_project_pose(0.0, 30.0, 0.0), 640, 480)
        self.assertIsNotNone(turned)
        self.assertAlmostEqual(turned[1], 30.0, delta=2.0)

        tilted = estimate_head_pose(_project_pose(0.0, 0.0, 20.0), 640, 480)
        self.assertIsNotNone(tilted)
        self.assertAlmostEqual(tilted[2], 20.0, delta=2.0)

    def test_head_pose_neutral_calibration(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        # Driver's camera is mounted slightly high, giving raw pitch = -10 deg when upright
        for _ in range(5):
            pitch, yaw, roll = det._calibrate_and_smooth_pose((-10.0, 4.0, -2.0), eyes_closed=False)
        self.assertAlmostEqual(pitch, 0.0, delta=0.5)
        self.assertAlmostEqual(yaw, 0.0, delta=0.5)
        self.assertAlmostEqual(roll, 0.0, delta=0.5)

        # Now real nod down of -25 deg relative to upright -> raw -35 deg
        for _ in range(15):
            pitch, _, _ = det._calibrate_and_smooth_pose((-35.0, 4.0, -2.0), eyes_closed=False)
        self.assertLess(pitch, -22.0)

    def test_brief_look_down_ignored_but_sustained_nod_triggers(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        # Brief 0.4s glance down at -25 deg -> no nod score
        s1, _, r1 = det._score_metrics(0.0, 0.0, 15.0, 0.0, -25.0, 0.0, 120.0, timestamp=1.0)
        s2, _, r2 = det._score_metrics(0.0, 0.0, 15.0, 0.0, -25.0, 0.0, 120.0, timestamp=1.4)
        self.assertEqual(s1, 0.0)
        self.assertEqual(s2, 0.0)
        self.assertEqual(r1, [])
        self.assertEqual(r2, [])

        # Sustained >= 1.0s downward nod -> triggers nod reason & score
        s3, _, r3 = det._score_metrics(0.0, 0.0, 15.0, 0.0, -25.0, 0.0, 120.0, timestamp=2.2)
        self.assertGreaterEqual(s3, 22.0)
        self.assertTrue(any("nod" in r.lower() for r in r3))

    def test_time_weighted_perclos_handles_irregular_intervals(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        # 8 rapid open frames over 0.8s (1.0..1.7)
        for i in range(8):
            det._update_temporal_metrics(1.0 + i * 0.1, eyes_closed=False, yawning=False)
        # Then closed from 2.0 to 3.0 (1.0s), then open from 3.0 to 5.0 (2.0s)
        det._update_temporal_metrics(2.0, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(3.0, eyes_closed=False, yawning=False)
        _, _, _, perclos = det._update_temporal_metrics(4.0, eyes_closed=False, yawning=False)
        # Observed total = 0.7 + 0.3 + 1.0 + 1.0 = 3.0s; closed = 1.0s -> ~0.333 (NOT 1/11 = 0.09)
        self.assertAlmostEqual(perclos, 1.0 / 3.0, delta=0.05)

    def test_normal_blink_and_startup_window_no_false_alert(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        # 20 frames over 4s with one normal 0.2s blink
        for i in range(20):
            ts = i * 0.2
            closed = (ts == 1.0)
            dur, _, blink_rate, perclos = det._update_temporal_metrics(ts, eyes_closed=closed, yawning=False)
            score, status, _ = det._score_metrics(dur, 0.0, blink_rate, perclos, 0.0, 0.0, 120.0, timestamp=ts)
            self.assertEqual(status, "alert")
            self.assertLess(score, 35.0)
        self.assertEqual(det._total_blinks, 1)

    def test_temporal_eye_closure_blink_and_repeated_prolonged(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        # Normal blink (0.2s)
        det._update_temporal_metrics(1.0, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(1.2, eyes_closed=False, yawning=False)
        self.assertEqual(det._total_blinks, 1)

        # First prolonged closure (2.2s at realistic frame spacing) -> drowsy
        det._update_temporal_metrics(2.0, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(2.5, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(3.0, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(3.5, eyes_closed=True, yawning=False)
        dur, _, blink_rate, perclos = det._update_temporal_metrics(4.2, eyes_closed=True, yawning=False)
        self.assertAlmostEqual(dur, 2.2, places=2)
        score, status, reasons = det._score_metrics(dur, 0.0, blink_rate, perclos, 0.0, 0.0, 120.0, timestamp=4.2)
        self.assertGreaterEqual(score, 35.0)
        self.assertIn(status, {"drowsy", "severe_drowsy"})
        self.assertTrue(any("eye closure" in r.lower() for r in reasons))

        # Eyes reopen, then second prolonged closure (1.7s) -> repeated reason & higher score
        det._update_temporal_metrics(4.8, eyes_closed=False, yawning=False)
        det._update_temporal_metrics(5.5, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(6.2, eyes_closed=True, yawning=False)
        det._update_temporal_metrics(6.7, eyes_closed=True, yawning=False)
        dur_rep, _, br_rep, p_rep = det._update_temporal_metrics(7.2, eyes_closed=True, yawning=False)
        score_rep, _, reasons_rep = det._score_metrics(dur_rep, 0.0, br_rep, p_rep, 0.0, 0.0, 120.0, timestamp=7.2)
        self.assertTrue(any("repeated" in r.lower() for r in reasons_rep))
        self.assertGreater(score_rep, score)

    def test_unreliable_landmarks_and_face_loss_clear_streaks(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        # Simulate dark frame reliability rejection
        open_eye = [(100, 100), (105, 96), (110, 96), (115, 100), (110, 104), (105, 104)]
        right_eye = [(140, 100), (145, 96), (150, 96), (155, 100), (150, 104), (145, 104)]
        mouth = [(110, 130), (145, 130), (120, 129), (120, 131), (127, 129), (127, 131), (135, 129), (135, 131)]
        ok_dark, reason_dark = det._landmarks_reliable(open_eye, right_eye, mouth, (80, 60, 200, 200), 640, 480, 12.0)
        self.assertFalse(ok_dark)
        self.assertIn("dark", reason_dark.lower())

        # Tiny eye width rejected
        tiny_eye = [(100, 100), (101, 99), (102, 99), (103, 100), (102, 101), (101, 101)]
        ok_tiny, _ = det._landmarks_reliable(tiny_eye, right_eye, mouth, (80, 60, 200, 200), 640, 480, 120.0)
        self.assertFalse(ok_tiny)

        # Face loss clears active eye closure streak
        det._update_temporal_metrics(1.0, eyes_closed=True, yawning=False)
        self.assertIsNotNone(det._eye_closed_since)
        det._clear_active_streaks()
        self.assertIsNone(det._eye_closed_since)
        self.assertFalse(det._prev_eyes_closed)

    def test_low_baseline_open_ear_at_3fps_no_false_alert_and_real_closure_still_triggers(self):
        # Exact regression for production readings: open eyes EAR=0.173 (left 0.19, right 0.16) at 3 FPS
        det = DrowsinessDetector(enable_mediapipe=False)
        dt = 1.0 / 3.0
        for i in range(60):  # 20s sitting normally with eyes open
            ts = i * dt
            # Include one natural 1-frame blink around 10s
            if i == 30:
                l_ear, r_ear = 0.10, 0.09
            else:
                l_ear, r_ear = 0.19, 0.156
            raw_ear = (l_ear + r_ear) / 2.0
            det._smooth_ear = det._ema(det._smooth_ear, raw_ear, alpha=0.70)
            closed = det._classify_eyes_closed(
                det._smooth_ear, l_ear, r_ear, head_pitch=0.0, head_yaw=0.0, brightness=120.0
            )
            dur, ydur, br, perclos = det._update_temporal_metrics(ts, eyes_closed=closed, yawning=False)
            score, status, _ = det._score_metrics(dur, ydur, br, perclos, 0.0, 0.0, 120.0, timestamp=ts)
            self.assertEqual(status, "alert", f"False alert at frame {i}: score={score}, closed={closed}")
            self.assertLess(perclos, 0.10)
        self.assertEqual(det._total_blinks, 1)

        # Now driver genuinely closes eyes (EAR=0.095) for ~3.6s at 3 FPS -> MUST trigger drowsiness
        last_score, last_status, last_reasons, last_dur = 0.0, "alert", [], 0.0
        for j in range(12):
            ts = (60 + j) * dt
            l_ear, r_ear = 0.10, 0.09
            raw_ear = (l_ear + r_ear) / 2.0
            det._smooth_ear = det._ema(det._smooth_ear, raw_ear, alpha=0.70)
            closed = det._classify_eyes_closed(
                det._smooth_ear, l_ear, r_ear, head_pitch=0.0, head_yaw=0.0, brightness=120.0
            )
            last_dur, ydur, br, perclos = det._update_temporal_metrics(ts, eyes_closed=closed, yawning=False)
            last_score, last_status, last_reasons = det._score_metrics(
                last_dur, ydur, br, perclos, 0.0, 0.0, 120.0, timestamp=ts
            )
        self.assertGreaterEqual(last_dur, 3.0)
        self.assertIn(last_status, {"drowsy", "severe_drowsy"})
        self.assertGreaterEqual(last_score, 60.0)
        self.assertTrue(any("eye closure" in r.lower() for r in last_reasons))

    def test_starting_with_eyes_closed_never_calibrates_as_open(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        for _ in range(10):
            closed = det._classify_eyes_closed(0.09, 0.09, 0.09, head_pitch=0.0, head_yaw=0.0, brightness=120.0)
            self.assertTrue(closed)
        self.assertIsNone(det._baseline_open_ear)
        close_t, _ = det._effective_ear_thresholds()
        self.assertEqual(close_t, det.t.ear_closed_threshold)

    def test_wide_eyes_preserve_global_threshold(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        for _ in range(10):
            closed = det._classify_eyes_closed(0.32, 0.32, 0.32, head_pitch=0.0, head_yaw=0.0, brightness=120.0)
            self.assertFalse(closed)
        close_t, _ = det._effective_ear_thresholds()
        self.assertEqual(close_t, det.t.ear_closed_threshold)

    def test_unilateral_eye_occlusion_does_not_trigger_bilateral_closure(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        for _ in range(6):
            det._classify_eyes_closed(0.25, 0.25, 0.25, head_pitch=0.0, head_yaw=0.0, brightness=120.0)
        # One eye occluded/winking (0.09), other eye clearly open (0.25) -> mean 0.17 < 0.18, must NOT close
        closed = det._classify_eyes_closed(0.17, 0.25, 0.09, head_pitch=0.0, head_yaw=0.0, brightness=120.0)
        self.assertFalse(closed)

    def test_perclos_ignores_face_loss_gap(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        det._update_temporal_metrics(0.0, eyes_closed=False, yawning=False)
        det._update_temporal_metrics(0.5, eyes_closed=False, yawning=False)
        det._update_temporal_metrics(1.0, eyes_closed=True, yawning=False)
        det._clear_active_streaks()  # Face disappears for 1.2s
        det._update_temporal_metrics(2.2, eyes_closed=False, yawning=False)
        _, _, _, perclos = det._update_temporal_metrics(2.7, eyes_closed=False, yawning=False)
        self.assertEqual(perclos, 0.0)

    def test_analyze_blank_frame_reports_no_face(self):
        det = DrowsinessDetector(enable_mediapipe=False)
        frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        res = det.analyze(frame, timestamp=1.0)
        self.assertFalse(res.face_detected)
        self.assertEqual(res.status, "no_face")
        self.assertEqual(res.score, 0.0)


if __name__ == "__main__":
    unittest.main()
