"""Driver profile management and administrator analytics/control endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.alerts import notification_channel_status
from backend.app.api.deps import get_current_user, require_admin
from backend.app.config import settings
from backend.app.db.connection import get_db
from backend.app.db.models import DriverProfile, Incident, MonitoringSession, User

router = APIRouter(prefix="/api/drivers", tags=["drivers"])


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    license_number: Optional[str] = Field(default=None, max_length=64)
    vehicle_plate: Optional[str] = Field(default=None, max_length=32)
    vehicle_model: Optional[str] = Field(default=None, max_length=80)
    phone_number: Optional[str] = Field(default=None, max_length=32)
    emergency_contact_name: Optional[str] = Field(default=None, max_length=120)
    emergency_contact_phone: Optional[str] = Field(default=None, max_length=32)
    emergency_contact_email: Optional[str] = Field(default=None, max_length=255)
    medical_notes: Optional[str] = Field(default=None, max_length=1000)


class DriverStatusUpdate(BaseModel):
    is_active: bool


def _get_or_create_profile(db: Session, user: User) -> DriverProfile:
    profile = db.execute(select(DriverProfile).where(DriverProfile.user_id == user.id)).scalar_one_or_none()
    if profile is None:
        profile = DriverProfile(user_id=user.id)
        db.add(profile)
        db.commit()
        db.refresh(profile)
    return profile


def _serialize_profile(user: User, profile: DriverProfile) -> dict:
    return {
        "user_id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "license_number": profile.license_number or "",
        "vehicle_plate": profile.vehicle_plate or "",
        "vehicle_model": profile.vehicle_model or "",
        "phone_number": profile.phone_number or "",
        "emergency_contact_name": profile.emergency_contact_name or "",
        "emergency_contact_phone": profile.emergency_contact_phone or "",
        "emergency_contact_email": profile.emergency_contact_email or "",
        "medical_notes": profile.medical_notes or "",
        "updated_at": profile.updated_at.isoformat() if profile.updated_at else None,
    }


@router.get("/profile")
def get_profile(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    profile = _get_or_create_profile(db, current_user)
    return _serialize_profile(current_user, profile)


@router.put("/profile")
def update_profile(
    payload: ProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    profile = _get_or_create_profile(db, current_user)
    if payload.full_name is not None:
        current_user.full_name = payload.full_name.strip()
    for field_name in (
        "license_number",
        "vehicle_plate",
        "vehicle_model",
        "phone_number",
        "emergency_contact_name",
        "emergency_contact_phone",
        "emergency_contact_email",
        "medical_notes",
    ):
        val = getattr(payload, field_name)
        if val is not None:
            setattr(profile, field_name, val.strip())
    db.commit()
    db.refresh(current_user)
    db.refresh(profile)
    return _serialize_profile(current_user, profile)


@router.get("/admin/list")
def admin_list_drivers(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    users = db.execute(select(User).order_by(User.created_at.desc())).scalars().all()
    items = []
    for u in users:
        profile = db.execute(select(DriverProfile).where(DriverProfile.user_id == u.id)).scalar_one_or_none()
        inc_count = db.execute(select(func.count(Incident.id)).where(Incident.user_id == u.id)).scalar_one()
        sess_count = db.execute(
            select(func.count(MonitoringSession.id)).where(MonitoringSession.user_id == u.id)
        ).scalar_one()
        items.append(
            {
                "id": u.id,
                "email": u.email,
                "full_name": u.full_name,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat(),
                "vehicle_plate": profile.vehicle_plate if profile else "",
                "emergency_contact_name": profile.emergency_contact_name if profile else "",
                "incident_count": inc_count,
                "session_count": sess_count,
            }
        )
    return {"drivers": items}


@router.patch("/admin/{user_id}/status")
def admin_toggle_driver_status(
    user_id: int,
    payload: DriverStatusUpdate,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if user_id == admin.id and not payload.is_active:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot deactivate your own admin account.")
    target = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    target.is_active = payload.is_active
    db.commit()
    return {"id": target.id, "is_active": target.is_active}


@router.get("/admin/summary")
def admin_summary(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    total_users = db.execute(select(func.count(User.id))).scalar_one()
    total_drivers = db.execute(select(func.count(User.id)).where(User.role == "driver")).scalar_one()
    total_sessions = db.execute(select(func.count(MonitoringSession.id))).scalar_one()
    active_sessions = db.execute(
        select(func.count(MonitoringSession.id)).where(MonitoringSession.status == "active")
    ).scalar_one()
    total_incidents = db.execute(select(func.count(Incident.id))).scalar_one()
    unack_incidents = db.execute(select(func.count(Incident.id)).where(Incident.acknowledged.is_(False))).scalar_one()

    by_category_rows = db.execute(
        select(Incident.category, func.count(Incident.id)).group_by(Incident.category)
    ).all()
    by_severity_rows = db.execute(
        select(Incident.severity, func.count(Incident.id)).group_by(Incident.severity)
    ).all()

    return {
        "totals": {
            "users": total_users,
            "drivers": total_drivers,
            "sessions": total_sessions,
            "active_sessions": active_sessions,
            "incidents": total_incidents,
            "unacknowledged_incidents": unack_incidents,
        },
        "by_category": {k: v for k, v in by_category_rows},
        "by_severity": {k: v for k, v in by_severity_rows},
        "channels": notification_channel_status(),
        "config": {
            "database_backend": settings.database_url.split("://", 1)[0],
            "yolo_alcohol_weights_present": settings.yolo_alcohol_weights.exists(),
            "yolo_fallback_weights_present": settings.yolo_fallback_weights.exists(),
            "save_incident_snapshots": settings.save_incident_snapshots,
            "using_default_secret": settings.using_default_secret,
            "thresholds": {
                "ear_closed_threshold": settings.thresholds.ear_closed_threshold,
                "ear_consecutive_sec": settings.thresholds.ear_consecutive_sec,
                "mar_yawn_threshold": settings.thresholds.mar_yawn_threshold,
                "yolo_confidence": settings.thresholds.yolo_confidence,
                "incident_cooldown_sec": settings.thresholds.incident_cooldown_sec,
                "warning_score": settings.thresholds.warning_score,
                "high_score": settings.thresholds.high_score,
                "critical_score": settings.thresholds.critical_score,
            },
        },
    }
