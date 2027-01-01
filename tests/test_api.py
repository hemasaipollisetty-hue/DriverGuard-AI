"""Integration tests for FastAPI endpoints, authentication, RBAC, sessions, and WebSocket."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

# Ensure required env var exists if running standalone without a local .env file
os.environ.setdefault("JWT_SECRET_KEY", secrets.token_urlsafe(32))

from backend.app import alerts, config, main, risk_engine, security  # noqa: E402
from backend.app.api import drivers, monitor  # noqa: E402
from backend.app.db import connection, seed  # noqa: E402
from backend.app.detectors import alcohol, distress, drowsiness  # noqa: E402

_SETTINGS_MODULES = (
    config,
    main,
    security,
    alerts,
    risk_engine,
    drivers,
    monitor,
    connection,
    seed,
    alcohol,
    distress,
    drowsiness,
)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a brand-new isolated temporary SQLite database for this test run
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        cls._db_path = Path(tmp.name)
        db_url = f"sqlite:///{cls._db_path.as_posix()}"

        # Ephemeral per-run credentials & secret (never touches real .env or DB)
        cls._admin_email = "admin@test.example.com"
        cls._admin_password = secrets.token_urlsafe(18)
        cls._driver_email = "driver@test.example.com"
        cls._driver_password = secrets.token_urlsafe(18)
        test_secret = secrets.token_urlsafe(32)

        cls._test_settings = dataclasses.replace(
            config.settings,
            database_url=db_url,
            jwt_secret_key=test_secret,
            enable_mediapipe=False,
            enable_yolo=False,
            seed_demo_users=True,
            default_admin_email=cls._admin_email,
            default_admin_password=cls._admin_password,
            default_driver_email=cls._driver_email,
            default_driver_password=cls._driver_password,
        )

        # Build an isolated SQLAlchemy engine & SessionLocal bound strictly to the temp DB
        cls._test_engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
            future=True,
        )

        @event.listens_for(cls._test_engine, "connect")
        def _set_sqlite_fk(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

        cls._test_session_local = sessionmaker(
            bind=cls._test_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

        # Patch settings, engine, and SessionLocal across all modules regardless of import order
        cls._stack = contextlib.ExitStack()
        for mod in _SETTINGS_MODULES:
            if hasattr(mod, "settings"):
                cls._stack.enter_context(mock.patch.object(mod, "settings", cls._test_settings))
        cls._stack.enter_context(mock.patch.object(connection, "engine", cls._test_engine))
        cls._stack.enter_context(mock.patch.object(connection, "SessionLocal", cls._test_session_local))
        cls._stack.enter_context(mock.patch.object(main, "SessionLocal", cls._test_session_local))
        cls._stack.enter_context(mock.patch.object(monitor, "SessionLocal", cls._test_session_local))

        # Ensure no stale REST pipelines remain from earlier tests
        monitor._rest_pipelines.clear()

        cls.client_ctx = TestClient(main.app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        try:
            for pipeline in monitor._rest_pipelines.values():
                pipeline.close()
            monitor._rest_pipelines.clear()
            cls.client_ctx.__exit__(None, None, None)
        finally:
            try:
                cls._test_engine.dispose()
            finally:
                cls._stack.close()
                for suffix in ("", "-wal", "-shm", "-journal"):
                    p = Path(str(cls._db_path) + suffix)
                    try:
                        if p.exists():
                            p.unlink()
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
        admin_token = self._login(self._admin_email, self._admin_password)
        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        ok = self.client.get("/api/drivers/admin/summary", headers=admin_headers)
        self.assertEqual(ok.status_code, 200)
        self.assertGreaterEqual(ok.json()["totals"]["drivers"], 2)

    def test_session_frame_analysis_and_websocket(self):
        token = self._login(self._driver_email, self._driver_password)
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
