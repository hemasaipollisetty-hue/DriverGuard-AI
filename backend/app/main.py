"""FastAPI application entrypoint for the Vision-Based Driver Monitoring System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api import auth, drivers, incidents, monitor
from backend.app.config import settings
from backend.app.db.connection import SessionLocal, init_db
from backend.app.db.seed import seed_default_users


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        seed_default_users(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=(
        "Real-time multi-model driver safety monitoring API combining drowsiness detection "
        "(MediaPipe Face Mesh EAR/MAR/Head Pose), alcohol-related risk cues (YOLOv8/YOLO11 + "
        "behavioral sway), and potential medical distress posture/unresponsiveness monitoring."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(drivers.router)
app.include_router(incidents.router)
app.include_router(monitor.router)


@app.get("/api/health", tags=["system"])
def health_check():
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.environment,
        "database": settings.database_url.split("://", 1)[0],
    }
