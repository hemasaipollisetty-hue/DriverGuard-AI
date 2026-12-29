"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR / "backend" / ".env")


ALCOHOL_DISCLAIMER = (
    "Visual indicators suggest possible impairment risk only. "
    "A camera cannot measure Blood Alcohol Concentration (BAC) or confirm alcohol consumption."
)

CARDIAC_DISTRESS_DISCLAIMER = (
    "A camera cannot diagnose a heart attack or cardiac condition. "
    "Alerts indicate unusual visual posture or unresponsiveness requiring prompt medical assessment."
)


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(raw: str | None) -> List[str]:
    if not raw:
        return ["http://localhost:5173", "http://127.0.0.1:5173"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class ThresholdConfig:
    """Temporal and geometric thresholds for detection and risk fusion."""

    # Drowsiness (MediaPipe EAR/MAR/Head Pose)
    ear_closed_threshold: float = 0.21
    ear_consecutive_sec: float = 1.5
    ear_severe_sec: float = 3.0
    mar_yawn_threshold: float = 0.60
    yawn_consecutive_sec: float = 1.0
    blink_low_rate_per_min: float = 6.0
    blink_high_rate_per_min: float = 30.0
    perclos_window_sec: float = 60.0
    perclos_warning_ratio: float = 0.20
    head_nod_pitch_deg: float = -18.0
    head_turn_yaw_deg: float = 30.0

    # Alcohol-related visual risk cues
    yolo_confidence: float = float(os.getenv("YOLO_CONFIDENCE", "0.40"))
    container_persist_sec: float = 0.8
    sway_yaw_std_threshold: float = 10.5
    sway_roll_std_threshold: float = 8.0
    alcohol_window_sec: float = 15.0

    # Potential distress (posture / head droop / unresponsiveness)
    head_droop_pitch_deg: float = -24.0
    head_droop_sec: float = 3.0
    posture_drop_ratio: float = 0.14
    unresponsive_motion_threshold: float = 2.0
    unresponsive_sec: float = 5.0
    face_lost_after_drop_sec: float = 2.0

    # Risk engine fusion & anti-spam cooldowns
    risk_ema_alpha: float = 0.35
    incident_cooldown_sec: float = 15.0
    warning_score: float = 40.0
    high_score: float = 65.0
    critical_score: float = 82.0


def _require_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret:
        raise RuntimeError(
            "JWT_SECRET_KEY environment variable is required and cannot be empty. "
            "Set it in .env (for example: python -c \"import secrets; print(secrets.token_urlsafe(32))\")."
        )
    return secret


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Vision-Based Driver Monitoring System")
    environment: str = os.getenv("ENVIRONMENT", "development")
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'driver_monitoring.db').as_posix()}")

    jwt_secret_key: str = field(default_factory=_require_jwt_secret)
    jwt_expire_minutes: int = int(os.getenv("JWT_EXPIRE_MINUTES", "480"))
    cors_origins: List[str] = field(default_factory=lambda: _parse_origins(os.getenv("CORS_ORIGINS")))

    enable_mediapipe: bool = _as_bool(os.getenv("ENABLE_MEDIAPIPE"), True)
    enable_yolo: bool = _as_bool(os.getenv("ENABLE_YOLO"), True)
    yolo_alcohol_weights: Path = BASE_DIR / os.getenv("YOLO_ALCOHOL_WEIGHTS", "ml/weights/alcohol_yolo11n.pt")
    yolo_fallback_weights: Path = BASE_DIR / os.getenv("YOLO_FALLBACK_WEIGHTS", "ml/weights/yolo11n.pt")

    save_incident_snapshots: bool = _as_bool(os.getenv("SAVE_INCIDENT_SNAPSHOTS"), False)

    # Notification integrations
    smtp_host: str = os.getenv("SMTP_HOST", "")
    smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    smtp_username: str = os.getenv("SMTP_USERNAME", "")
    smtp_password: str = os.getenv("SMTP_PASSWORD", "")
    smtp_from_email: str = os.getenv("SMTP_FROM_EMAIL", "")
    alert_webhook_url: str = os.getenv("ALERT_WEBHOOK_URL", "")
    alert_webhook_timeout: float = float(os.getenv("ALERT_WEBHOOK_TIMEOUT", "5.0"))

    # Seed defaults (disabled unless explicitly enabled via environment variables)
    seed_demo_users: bool = _as_bool(os.getenv("SEED_DEMO_USERS"), False)
    default_admin_email: str = os.getenv("DEFAULT_ADMIN_EMAIL", "").strip()
    default_admin_password: str = os.getenv("DEFAULT_ADMIN_PASSWORD", "")
    default_driver_email: str = os.getenv("DEFAULT_DRIVER_EMAIL", "").strip()
    default_driver_password: str = os.getenv("DEFAULT_DRIVER_PASSWORD", "")

    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)

    @property
    def using_default_secret(self) -> bool:
        low = self.jwt_secret_key.lower()
        return (
            low.startswith("change-this-")
            or low.startswith("replace_with_")
            or low.startswith("dev-only-insecure-secret")
        )


settings = Settings()
