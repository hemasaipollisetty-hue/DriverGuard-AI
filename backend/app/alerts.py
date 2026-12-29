"""Intelligent multi-channel alert dispatcher & incident persistence.

Supports:
  - Database incident recording & alert audit log
  - Optional SMTP email dispatch to the driver's emergency contact
  - Optional HTTP webhook dispatch (e.g. Slack/Discord/emergency backend)

Honesty guarantee:
  When SMTP or webhook credentials are NOT configured, delivery_status is explicitly
  recorded as "dry_run" (never falsely reported as "sent").
"""

from __future__ import annotations

import json
import smtplib
from email.message import EmailMessage
from typing import List, Optional

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.db.models import AlertLog, DriverProfile, Incident, User
from backend.app.risk_engine import AlertTrigger


def notification_channel_status() -> dict:
    """Expose which external alert channels are actually configured."""
    smtp_ready = bool(settings.smtp_host and settings.smtp_from_email)
    webhook_ready = bool(settings.alert_webhook_url)
    return {
        "ui_banner": "active",
        "web_audio": "active",
        "email_smtp": "configured" if smtp_ready else "dry_run_unconfigured",
        "webhook": "configured" if webhook_ready else "dry_run_unconfigured",
    }


def _send_smtp_email(recipient: str, subject: str, body: str) -> tuple[str, str]:
    if not (settings.smtp_host and settings.smtp_from_email and recipient):
        return "dry_run", "SMTP credentials or emergency recipient email not configured."
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = settings.smtp_from_email
        msg["To"] = recipient
        msg.set_content(body)
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=6.0) as server:
            server.starttls()
            if settings.smtp_username and settings.smtp_password:
                server.login(settings.smtp_username, settings.smtp_password)
            server.send_message(msg)
        return "sent", f"SMTP alert sent to {recipient}"
    except Exception as exc:
        return "failed", f"SMTP send failed: {exc}"


def _send_webhook(payload: dict) -> tuple[str, str]:
    if not settings.alert_webhook_url:
        return "dry_run", "ALERT_WEBHOOK_URL not configured."
    try:
        resp = httpx.post(
            settings.alert_webhook_url,
            json=payload,
            timeout=settings.alert_webhook_timeout,
        )
        if 200 <= resp.status_code < 300:
            return "sent", f"Webhook returned HTTP {resp.status_code}"
        return "failed", f"Webhook returned HTTP {resp.status_code}"
    except Exception as exc:
        return "failed", f"Webhook failed: {exc}"


def dispatch_triggers(
    db: Session,
    user: User,
    session_id: Optional[int],
    triggers: List[AlertTrigger],
) -> List[Incident]:
    """Persist triggered incidents and dispatch multi-channel notifications."""
    if not triggers:
        return []

    profile = db.execute(select(DriverProfile).where(DriverProfile.user_id == user.id)).scalar_one_or_none()
    emergency_email = (profile.emergency_contact_email or "") if profile else ""

    created: List[Incident] = []
    for trigger in triggers:
        incident = Incident(
            session_id=session_id,
            user_id=user.id,
            category=trigger.category,
            severity=trigger.severity,
            risk_score=trigger.risk_score,
            confidence=trigger.confidence,
            summary=trigger.summary[:280],
            explanation_json=json.dumps(trigger.explanation),
            disclaimer=trigger.disclaimer,
        )
        db.add(incident)
        db.flush()

        # Always log UI banner & Web Audio channels
        db.add(
            AlertLog(
                incident_id=incident.id,
                channel="ui_banner",
                recipient=user.email,
                delivery_status="logged",
                detail=f"{trigger.severity.upper()} banner pushed to live monitor",
            )
        )
        db.add(
            AlertLog(
                incident_id=incident.id,
                channel="audio",
                recipient=user.email,
                delivery_status="logged",
                detail="Client Web Audio alarm requested",
            )
        )

        # Escalate high/critical events to external emergency contacts
        if trigger.severity in {"high", "critical"}:
            subject = f"[DMS {trigger.severity.upper()}] {trigger.category.replace('_', ' ').title()} Alert"
            body = (
                f"Driver: {user.full_name} ({user.email})\n"
                f"Category: {trigger.category}\n"
                f"Severity: {trigger.severity.upper()}\n"
                f"Risk Score: {trigger.risk_score:.1f}/100\n"
                f"Summary: {trigger.summary}\n"
                f"Detected At (UTC): {incident.detected_at.isoformat()}\n"
            )
            if trigger.disclaimer:
                body += f"\nNote: {trigger.disclaimer}\n"

            email_status, email_detail = _send_smtp_email(emergency_email, subject, body)
            db.add(
                AlertLog(
                    incident_id=incident.id,
                    channel="email",
                    recipient=emergency_email or "unconfigured",
                    delivery_status=email_status,
                    detail=email_detail,
                )
            )

            webhook_status, webhook_detail = _send_webhook(
                {
                    "incident_id": incident.id,
                    "driver_email": user.email,
                    "driver_name": user.full_name,
                    "category": trigger.category,
                    "severity": trigger.severity,
                    "risk_score": round(trigger.risk_score, 2),
                    "summary": trigger.summary,
                    "disclaimer": trigger.disclaimer,
                    "detected_at": incident.detected_at.isoformat(),
                }
            )
            db.add(
                AlertLog(
                    incident_id=incident.id,
                    channel="webhook",
                    recipient=settings.alert_webhook_url or "unconfigured",
                    delivery_status=webhook_status,
                    detail=webhook_detail,
                )
            )

        created.append(incident)

    db.commit()
    for inc in created:
        db.refresh(inc)
    return created
