"""Idempotent database seeding for initial admin and driver accounts.

NOTE: We intentionally do NOT seed fabricated incidents or fake alert records so that
analytics reflect only genuine monitoring detections.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.db.models import DriverProfile, User
from backend.app.security import hash_password


def seed_default_users(db: Session) -> None:
    if not settings.seed_demo_users:
        return

    if settings.default_admin_email and settings.default_admin_password:
        admin = db.execute(select(User).where(User.email == settings.default_admin_email)).scalar_one_or_none()
        if admin is None:
            admin = User(
                email=settings.default_admin_email,
                full_name="System Administrator",
                password_hash=hash_password(settings.default_admin_password),
                role="admin",
                is_active=True,
            )
            db.add(admin)

    if settings.default_driver_email and settings.default_driver_password:
        driver = db.execute(select(User).where(User.email == settings.default_driver_email)).scalar_one_or_none()
        if driver is None:
            driver = User(
                email=settings.default_driver_email,
                full_name="Demo Driver",
                password_hash=hash_password(settings.default_driver_password),
                role="driver",
                is_active=True,
            )
            db.add(driver)
            db.flush()
            db.add(
                DriverProfile(
                    user_id=driver.id,
                    license_number="DL-DEMO-0001",
                    vehicle_plate="KA-01-DMS-101",
                    vehicle_model="Evaluation Test Vehicle",
                    emergency_contact_name="Emergency Desk",
                    emergency_contact_email="",
                    emergency_contact_phone="",
                    medical_notes="",
                )
            )

    db.commit()
