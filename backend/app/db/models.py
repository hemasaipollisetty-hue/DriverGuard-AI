"""Relational database schema for driver monitoring, incidents, and alert history."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.connection import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="driver")  # driver | admin
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    driver_profile: Mapped[Optional["DriverProfile"]] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    sessions: Mapped[List["MonitoringSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class DriverProfile(Base):
    __tablename__ = "driver_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    license_number: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    vehicle_plate: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    vehicle_model: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    phone_number: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    emergency_contact_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    emergency_contact_phone: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    emergency_contact_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    medical_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    user: Mapped["User"] = relationship(back_populates="driver_profile")


class MonitoringSession(Base):
    __tablename__ = "monitoring_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    camera_label: Mapped[str] = mapped_column(String(120), default="Primary Webcam", nullable=False)
    frames_processed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    peak_risk_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_fps: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    active_engines_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="active", nullable=False)  # active | completed

    user: Mapped["User"] = relationship(back_populates="sessions")
    incidents: Mapped[List["Incident"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class Incident(Base):
    __tablename__ = "incidents"
    __table_args__ = (
        Index("ix_incidents_user_time", "user_id", "detected_at"),
        Index("ix_incidents_category_severity", "category", "severity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("monitoring_sessions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False)  # drowsiness | alcohol_risk | cardiac_distress
    severity: Mapped[str] = mapped_column(String(20), nullable=False)  # warning | high | critical
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    summary: Mapped[str] = mapped_column(String(280), nullable=False)
    explanation_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    disclaimer: Mapped[str] = mapped_column(Text, default="", nullable=False)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    acknowledged_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    acknowledged_by: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)

    session: Mapped[Optional["MonitoringSession"]] = relationship(back_populates="incidents")
    alert_logs: Mapped[List["AlertLog"]] = relationship(back_populates="incident", cascade="all, delete-orphan")


class AlertLog(Base):
    __tablename__ = "alert_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    incident_id: Mapped[int] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False, index=True)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)  # ui_banner | audio | email | webhook
    recipient: Mapped[str] = mapped_column(String(255), nullable=False, default="dashboard")
    delivery_status: Mapped[str] = mapped_column(String(32), nullable=False)  # sent | dry_run | failed | logged
    detail: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    incident: Mapped["Incident"] = relationship(back_populates="alert_logs")
