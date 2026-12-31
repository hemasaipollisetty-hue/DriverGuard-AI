"""Live monitoring status, REST single-frame analysis, and real-time WebSocket stream."""

from __future__ import annotations

import json
from typing import Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.alerts import dispatch_triggers, notification_channel_status
from backend.app.api.deps import get_current_user
from backend.app.config import ALCOHOL_DISCLAIMER, CARDIAC_DISTRESS_DISCLAIMER, settings
from backend.app.db.connection import SessionLocal, get_db
from backend.app.db.models import MonitoringSession, User
from backend.app.pipeline import MonitoringPipeline, decode_base64_frame, decode_image_bytes
from backend.app.security import decode_access_token

router = APIRouter(prefix="/api/monitor", tags=["monitor"])

# In-memory per-user REST pipeline cache (for HTTP frame analysis)
_rest_pipelines: Dict[int, MonitoringPipeline] = {}
_cached_pkg_probe: Optional[Dict[str, bool]] = None


def _probe_runtime_capabilities() -> dict:
    global _cached_pkg_probe
    if _cached_pkg_probe is None:
        try:
            import mediapipe as mp  # type: ignore

            mp_available = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        except Exception:
            mp_available = False

        try:
            import ultralytics  # noqa: F401, type: ignore

            ultralytics_available = True
        except Exception:
            ultralytics_available = False

        _cached_pkg_probe = {
            "mp_available": mp_available,
            "ultralytics_available": ultralytics_available,
        }

    mp_available = _cached_pkg_probe["mp_available"]
    ultralytics_available = _cached_pkg_probe["ultralytics_available"]

    custom_w = settings.yolo_alcohol_weights.exists()
    coco_w = settings.yolo_fallback_weights.exists()
    if ultralytics_available and custom_w:
        yolo_state = "active_custom"
    elif ultralytics_available and coco_w:
        yolo_state = "active_coco"
    elif not ultralytics_available:
        yolo_state = "ultralytics_not_installed"
    else:
        yolo_state = "weights_missing"

    return {
        "drowsiness_engine": "mediapipe_face_mesh" if (settings.enable_mediapipe and mp_available) else "opencv_fallback",
        "mediapipe_installed": mp_available,
        "ultralytics_installed": ultralytics_available,
        "yolo_status": yolo_state,
        "yolo_custom_weights_found": custom_w,
        "yolo_fallback_weights_found": coco_w,
        "distress_engine": "mediapipe_pose_and_motion" if (settings.enable_mediapipe and mp_available) else "opencv_posture_and_motion",
        "channels": notification_channel_status(),
        "disclaimers": {
            "alcohol_risk": ALCOHOL_DISCLAIMER,
            "cardiac_distress": CARDIAC_DISTRESS_DISCLAIMER,
        },
    }


@router.get("/status")
def monitor_status():
    return _probe_runtime_capabilities()


@router.post("/analyze-frame")
async def analyze_frame_http(
    file: UploadFile = File(...),
    session_id: Optional[int] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    raw = await file.read()
    frame = decode_image_bytes(raw)
    if frame is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or unreadable image frame.")

    pipeline = _rest_pipelines.get(current_user.id)
    if pipeline is None:
        pipeline = MonitoringPipeline()
        _rest_pipelines[current_user.id] = pipeline

    result, triggers = pipeline.process_frame(frame)
    saved_incidents = []
    if triggers:
        created = dispatch_triggers(db, current_user, session_id, triggers)
        saved_incidents = [
            {"id": i.id, "category": i.category, "severity": i.severity, "summary": i.summary}
            for i in created
        ]

    if session_id is not None:
        sess = db.execute(
            select(MonitoringSession).where(
                MonitoringSession.id == session_id,
                MonitoringSession.user_id == current_user.id,
            )
        ).scalar_one_or_none()
        if sess is not None:
            sess.frames_processed = pipeline.frames_processed
            sess.peak_risk_score = max(sess.peak_risk_score, pipeline.peak_risk_score)
            sess.avg_fps = pipeline.avg_fps
            sess.active_engines_json = json.dumps(pipeline.engines_info())
            db.commit()

    result["saved_incidents"] = saved_incidents
    return result


@router.post("/reset")
def reset_pipeline(current_user: User = Depends(get_current_user)):
    pipeline = _rest_pipelines.get(current_user.id)
    if pipeline is not None:
        pipeline.reset()
    return {"status": "reset"}


@router.websocket("/ws/monitor")
async def websocket_monitor(
    websocket: WebSocket,
    token: str = Query(...),
    session_id: Optional[int] = Query(default=None),
):
    payload = decode_access_token(token)
    if payload is None:
        await websocket.close(code=4401)
        return

    db = SessionLocal()
    try:
        user_id = int(payload["sub"])
        user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
        if user is None or not user.is_active:
            await websocket.close(code=4401)
            return

        sess = None
        if session_id is not None:
            sess = db.execute(
                select(MonitoringSession).where(
                    MonitoringSession.id == session_id,
                    MonitoringSession.user_id == user.id,
                )
            ).scalar_one_or_none()

        await websocket.accept()
        pipeline = MonitoringPipeline()

        await websocket.send_json(
            {
                "type": "ready",
                "engines": pipeline.engines_info(),
                "disclaimers": {
                    "alcohol_risk": ALCOHOL_DISCLAIMER,
                    "cardiac_distress": CARDIAC_DISTRESS_DISCLAIMER,
                },
            }
        )

        sync_every = 10
        while True:
            message = await websocket.receive_json()
            msg_type = message.get("type", "frame")

            if msg_type == "reset":
                pipeline.reset()
                await websocket.send_json({"type": "reset_ack"})
                continue

            if msg_type != "frame":
                continue

            image_data = message.get("image", "")
            frame = decode_base64_frame(image_data)
            if frame is None:
                await websocket.send_json({"type": "error", "detail": "Unable to decode video frame."})
                continue

            result, triggers = pipeline.process_frame(frame)
            saved_incidents = []
            if triggers:
                created = dispatch_triggers(db, user, sess.id if sess else None, triggers)
                saved_incidents = [
                    {
                        "id": inc.id,
                        "category": inc.category,
                        "severity": inc.severity,
                        "risk_score": round(inc.risk_score, 2),
                        "summary": inc.summary,
                        "disclaimer": inc.disclaimer,
                        "detected_at": inc.detected_at.isoformat(),
                    }
                    for inc in created
                ]

            if sess is not None and (pipeline.frames_processed % sync_every == 0 or triggers):
                sess.frames_processed = pipeline.frames_processed
                sess.peak_risk_score = max(sess.peak_risk_score, pipeline.peak_risk_score)
                sess.avg_fps = pipeline.avg_fps
                sess.active_engines_json = json.dumps(pipeline.engines_info())
                db.commit()

            result["type"] = "telemetry"
            result["saved_incidents"] = saved_incidents
            await websocket.send_json(result)

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass
    finally:
        try:
            if "pipeline" in locals():
                if "sess" in locals() and sess is not None:
                    sess.frames_processed = pipeline.frames_processed
                    sess.peak_risk_score = max(sess.peak_risk_score, pipeline.peak_risk_score)
                    sess.avg_fps = pipeline.avg_fps
                    sess.active_engines_json = json.dumps(pipeline.engines_info())
                    db.commit()
                pipeline.close()
        except Exception:
            pass
        db.close()
