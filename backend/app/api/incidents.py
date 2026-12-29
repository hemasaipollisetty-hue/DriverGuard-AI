"""Monitoring session lifecycle, incident history, analytics stats, and CSV export."""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from backend.app.api.deps import get_current_user
from backend.app.db.connection import get_db
from backend.app.db.models import AlertLog, Incident, MonitoringSession, User

router = APIRouter(prefix="/api", tags=["incidents"])


class StartSessionRequest(BaseModel):
    camera_label: str = Field(default="Primary Webcam", max_length=120)


def _serialize_incident(inc: Incident, driver_name: str = "", include_logs: bool = False) -> dict:
    try:
        explanation = json.loads(inc.explanation_json or "{}")
    except json.JSONDecodeError:
        explanation = {}
    data = {
        "id": inc.id,
        "session_id": inc.session_id,
        "user_id": inc.user_id,
        "driver_name": driver_name,
        "category": inc.category,
        "severity": inc.severity,
        "risk_score": round(inc.risk_score, 2),
        "confidence": round(inc.confidence, 2),
        "summary": inc.summary,
        "explanation": explanation,
        "disclaimer": inc.disclaimer,
        "detected_at": inc.detected_at.isoformat(),
        "acknowledged": inc.acknowledged,
        "acknowledged_at": inc.acknowledged_at.isoformat() if inc.acknowledged_at else None,
        "acknowledged_by": inc.acknowledged_by,
    }
    if include_logs:
        data["alert_logs"] = [
            {
                "id": log.id,
                "channel": log.channel,
                "recipient": log.recipient,
                "delivery_status": log.delivery_status,
                "detail": log.detail,
                "created_at": log.created_at.isoformat(),
            }
            for log in inc.alert_logs
        ]
    return data


@router.post("/sessions/start", status_code=status.HTTP_201_CREATED)
def start_session(
    payload: StartSessionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sess = MonitoringSession(
        user_id=current_user.id,
        camera_label=payload.camera_label.strip() or "Primary Webcam",
        status="active",
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return {
        "id": sess.id,
        "camera_label": sess.camera_label,
        "started_at": sess.started_at.isoformat(),
        "status": sess.status,
    }


@router.post("/sessions/{session_id}/end")
def end_session(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sess = db.execute(select(MonitoringSession).where(MonitoringSession.id == session_id)).scalar_one_or_none()
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    if sess.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized for this session.")

    sess.status = "completed"
    sess.ended_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(sess)
    return {
        "id": sess.id,
        "status": sess.status,
        "ended_at": sess.ended_at.isoformat(),
        "frames_processed": sess.frames_processed,
        "peak_risk_score": round(sess.peak_risk_score, 2),
        "avg_fps": round(sess.avg_fps, 1),
    }


@router.get("/sessions")
def list_sessions(
    limit: int = Query(default=25, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    stmt = select(MonitoringSession).order_by(desc(MonitoringSession.started_at)).limit(limit)
    if current_user.role != "admin":
        stmt = stmt.where(MonitoringSession.user_id == current_user.id)
    sessions = db.execute(stmt).scalars().all()
    return {
        "sessions": [
            {
                "id": s.id,
                "user_id": s.user_id,
                "camera_label": s.camera_label,
                "started_at": s.started_at.isoformat(),
                "ended_at": s.ended_at.isoformat() if s.ended_at else None,
                "frames_processed": s.frames_processed,
                "peak_risk_score": round(s.peak_risk_score, 2),
                "avg_fps": round(s.avg_fps, 1),
                "status": s.status,
            }
            for s in sessions
        ]
    }


@router.get("/incidents")
def list_incidents(
    category: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    acknowledged: Optional[bool] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    stmt = (
        select(Incident, User.full_name)
        .join(User, User.id == Incident.user_id)
        .order_by(desc(Incident.detected_at))
        .limit(limit)
    )
    if current_user.role != "admin":
        stmt = stmt.where(Incident.user_id == current_user.id)
    if category:
        stmt = stmt.where(Incident.category == category)
    if severity:
        stmt = stmt.where(Incident.severity == severity)
    if acknowledged is not None:
        stmt = stmt.where(Incident.acknowledged.is_(acknowledged))

    rows = db.execute(stmt).all()
    return {"incidents": [_serialize_incident(inc, driver_name=name) for inc, name in rows]}


@router.get("/incidents/stats")
def incident_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    stmt = select(Incident)
    if current_user.role != "admin":
        stmt = stmt.where(Incident.user_id == current_user.id)
    incidents = db.execute(stmt).scalars().all()

    by_category = defaultdict(int)
    by_severity = defaultdict(int)
    by_date = defaultdict(int)
    unack = 0

    for inc in incidents:
        by_category[inc.category] += 1
        by_severity[inc.severity] += 1
        by_date[inc.detected_at.strftime("%Y-%m-%d")] += 1
        if not inc.acknowledged:
            unack += 1

    timeline = [{"date": d, "count": by_date[d]} for d in sorted(by_date.keys())[-14:]]

    return {
        "total": len(incidents),
        "unacknowledged": unack,
        "by_category": dict(by_category),
        "by_severity": dict(by_severity),
        "daily_timeline": timeline,
    }


@router.get("/incidents/export")
def export_incidents_csv(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    stmt = select(Incident, User.full_name).join(User, User.id == Incident.user_id).order_by(desc(Incident.detected_at))
    if current_user.role != "admin":
        stmt = stmt.where(Incident.user_id == current_user.id)
    rows = db.execute(stmt).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["id", "detected_at_utc", "driver", "category", "severity", "risk_score", "confidence", "summary", "acknowledged"]
    )
    for inc, name in rows:
        writer.writerow(
            [
                inc.id,
                inc.detected_at.isoformat(),
                name,
                inc.category,
                inc.severity,
                round(inc.risk_score, 2),
                round(inc.confidence, 2),
                inc.summary,
                inc.acknowledged,
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=driver_incidents.csv"},
    )


@router.get("/incidents/{incident_id}")
def get_incident_detail(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    row = db.execute(
        select(Incident, User.full_name).join(User, User.id == Incident.user_id).where(Incident.id == incident_id)
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    inc, name = row
    if inc.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized to view this incident.")
    # Ensure alert logs loaded
    _ = db.execute(select(AlertLog).where(AlertLog.incident_id == inc.id)).scalars().all()
    return _serialize_incident(inc, driver_name=name, include_logs=True)


@router.post("/incidents/{incident_id}/acknowledge")
def acknowledge_incident(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    inc = db.execute(select(Incident).where(Incident.id == incident_id)).scalar_one_or_none()
    if inc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    if inc.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized.")
    inc.acknowledged = True
    inc.acknowledged_at = datetime.now(timezone.utc)
    inc.acknowledged_by = current_user.full_name
    db.commit()
    db.refresh(inc)
    return _serialize_incident(inc, driver_name=current_user.full_name)
