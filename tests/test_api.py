"""Integration tests for FastAPI endpoints, authentication, RBAC, sessions, and WebSocket."""

from __future__ import annotations

import base64
import os
import secrets
import tempfile
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient

# Isolate tests on a temporary SQLite file with ephemeral credentials
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
_ADMIN_EMAIL = "admin@test.example.com"
_ADMIN_PASSWORD = secrets.token_urlsafe(18)
_DRIVER_EMAIL = "driver@test.example.com"
_DRIVER_PASSWORD = secrets.token_urlsafe(18)
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp_db.name}"
os.environ["JWT_SECRET_KEY"] = secrets.token_urlsafe(32)
os.environ["ENABLE_MEDIAPIPE"] = "false"
os.environ["ENABLE_YOLO"] = "false"
os.environ["SEED_DEMO_USERS"] = "true"
os.environ["DEFAULT_ADMIN_EMAIL"] = _ADMIN_EMAIL
os.environ["DEFAULT_ADMIN_PASSWORD"] = _ADMIN_PASSWORD
os.environ["DEFAULT_DRIVER_EMAIL"] = _DRIVER_EMAIL
os.environ["DEFAULT_DRIVER_PASSWORD"] = _DRIVER_PASSWORD

from backend.app.main import app  # noqa: E402


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)
        try:
            os.unlink(_tmp_db.name)
        except OSError:
            pass

    def _login(self, email: str, password: str) -> str:
        resp = self.client.post("/api/auth/login", json={"email": email, "password": password})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["access_token"]

    def test_health_and_monitor_status(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        ms = self.client.get("/api/monitor/status")
        self.assertEqual(ms.status_code, 200)
        self.assertIn("disclaimers", ms.json())
        self.assertIn("alcohol_risk", ms.json()["disclaimers"])

    def test_register_login_and_rbac(self):
        reg = self.client.post(
            "/api/auth/register",
            json={
                "email": "newdriver@example.com",
                "full_name": "Test Driver",
                "password": "StrongPassword123!",
                "vehicle_plate": "TEST-01",
            },
        )
        self.assertEqual(reg.status_code, 201, reg.text)
        driver_token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {driver_token}"}

        # Profile read/update
        prof = self.client.get("/api/drivers/profile", headers=headers)
        self.assertEqual(prof.status_code, 200)
        self.assertEqual(prof.json()["vehicle_plate"], "TEST-01")

        # Driver MUST be blocked from admin endpoint
        blocked = self.client.get("/api/drivers/admin/summary", headers=headers)
        self.assertEqual(blocked.status_code, 403)

        # Admin MUST succeed
        admin_token = self._login(_ADMIN_EMAIL, _ADMIN_PASSWORD)
        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        ok = self.client.get("/api/drivers/admin/summary", headers=admin_headers)
        self.assertEqual(ok.status_code, 200)
        self.assertGreaterEqual(ok.json()["totals"]["drivers"], 2)

    def test_session_frame_analysis_and_websocket(self):
        token = self._login(_DRIVER_EMAIL, _DRIVER_PASSWORD)
        headers = {"Authorization": f"Bearer {token}"}

        sess = self.client.post("/api/sessions/start", json={"camera_label": "Unit Test Cam"}, headers=headers)
        self.assertEqual(sess.status_code, 201)
        sid = sess.json()["id"]

        # Create real JPEG image bytes
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        jpg_bytes = buf.tobytes()

        # REST single-frame analysis
        resp = self.client.post(
            "/api/monitor/analyze-frame",
            files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")},
            data={"session_id": str(sid)},
            headers=headers,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertIn("risk", data)
        self.assertIn("drowsiness", data)
        self.assertEqual(data["drowsiness"]["engine"], "opencv_fallback")

        # WebSocket streaming
        b64 = "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode("ascii")
        with self.client.websocket_connect(f"/api/monitor/ws/monitor?token={token}&session_id={sid}") as ws:
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "ready")
            ws.send_json({"type": "frame", "image": b64})
            telemetry = ws.receive_json()
            self.assertEqual(telemetry["type"], "telemetry")
            self.assertEqual(telemetry["frames_processed"], 1)

        # End session & export CSV
        end = self.client.post(f"/api/sessions/{sid}/end", headers=headers)
        self.assertEqual(end.status_code, 200)
        self.assertEqual(end.json()["status"], "completed")

        csv_resp = self.client.get("/api/incidents/export", headers=headers)
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("detected_at_utc", csv_resp.text)


if __name__ == "__main__":
    unittest.main()
