# System Architecture & Technical Design

## 1. Complete Project Architecture

The system follows a modular, decoupled, multi-model client–server architecture so that each AI detection task uses the most appropriate computer vision model rather than forcing every task into YOLO.

```mermaid
flowchart LR
    Cam["Webcam / Cabin Camera"] --> FE["React.js Frontend\n(VideoFeed + Charts + AlertBanner)"]
    FE <-->|"WebSocket JPEG frames\n& real-time JSON telemetry"| WS["FastAPI WebSocket\n/api/monitor/ws/monitor"]
    FE <-->|"REST API + JWT Auth"| API["FastAPI REST API\n(auth, drivers, incidents)"]

    WS --> Pipe["MonitoringPipeline\n(OpenCV frame decode)"]
    Pipe --> D1["DrowsinessDetector\nMediaPipe Face Mesh\n(EAR, MAR, solvePnP, PERCLOS)\n[Fallback: OpenCV Haar]"]
    Pipe --> D2["AlcoholRiskDetector\nYOLOv8 / YOLO11 Containers\n+ Head-Pose Sway Variance"]
    Pipe --> D3["CardiacDistressDetector\nMediaPipe Pose + Motion Energy\n+ Head-Droop / Drop Velocity"]

    D1 --> RE["RiskEngine\n(EMA smoothing, dominant-peak\nprotection, cooldown gating)"]
    D2 --> RE
    D3 --> RE

    RE --> AL["Alert Dispatcher\n(UI Banner, Web Audio,\nSMTP Email / Webhook)"]
    RE --> DB[("SQLAlchemy ORM\nSQLite / PostgreSQL / MySQL")]
    API --> DB
    AL --> DB
```

## 2. End-to-End System Workflow

1. Driver opens the React application and logs in (or registers a new driver profile with vehicle & emergency contact info).
2. Backend issues an Argon2id-verified HS256 JWT token.
3. Driver navigates to **Live Monitor** and clicks **Start Monitoring**, creating a `monitoring_sessions` record.
4. Browser captures webcam video via `navigator.mediaDevices.getUserMedia` and streams JPEG frames over WebSocket at ~4–5 FPS (throttled for responsive round-trips).
5. `MonitoringPipeline` decodes each frame in memory (never written to disk by default for privacy).
6. Three independent detectors execute sequentially on the frame:
   - `DrowsinessDetector`: computes EAR, MAR, blink rate, PERCLOS, and 3D head pose.
   - `AlcoholRiskDetector`: runs YOLO container detection (every 2nd frame) and rolling head-pose sway statistics.
   - `CardiacDistressDetector`: evaluates prolonged severe head droop, sudden downward posture drop, frame-difference motion energy, and post-drop face disappearance.
7. `RiskEngine` combines module scores with EMA smoothing, dominant-peak safety protection, explainable reason strings, and per-category cooldowns (anti-spam false-positive reduction).
8. Any triggered alert is persisted in `incidents` and `alert_logs`, escalated to SMTP/webhook (or explicitly recorded as `dry_run` if unconfigured), and streamed back to the client.
9. The frontend draws real bounding boxes and landmark points over the live canvas, updates Chart.js telemetry, triggers the Web Audio API alarm, and displays clear safety/medical disclaimers.
10. Historical incidents, filters, CSV export, and admin readiness panels query the REST API.

## 3. Database Schema (Relational / SQLAlchemy 2.0)

| Table | Purpose | Key Columns |
| --- | --- | --- |
| `users` | Authentication & RBAC | `id`, `email` (unique), `full_name`, `password_hash` (Argon2id), `role` (`driver` \| `admin`), `is_active`, `created_at` |
| `driver_profiles` | Vehicle & emergency contact metadata | `id`, `user_id` (FK unique), `license_number`, `vehicle_plate`, `vehicle_model`, `emergency_contact_name`, `emergency_contact_email`, `emergency_contact_phone`, `medical_notes` |
| `monitoring_sessions` | Per-drive telemetry session | `id`, `user_id` (FK), `started_at`, `ended_at`, `camera_label`, `frames_processed`, `peak_risk_score`, `avg_fps`, `active_engines_json`, `status` |
| `incidents` | Persisted safety alert events | `id`, `session_id` (FK), `user_id` (FK), `category`, `severity`, `risk_score`, `confidence`, `summary`, `explanation_json`, `disclaimer`, `detected_at`, `acknowledged` |
| `alert_logs` | Multi-channel notification audit trail | `id`, `incident_id` (FK), `channel` (`ui_banner`/`audio`/`email`/`webhook`), `recipient`, `delivery_status` (`logged`/`sent`/`dry_run`/`failed`), `detail`, `created_at` |

Supports **SQLite** (zero-config local run) and **PostgreSQL / MySQL** by simply updating `DATABASE_URL` in `.env`.

## 4. AI Model Selection Rationale

| Task | Recommended Model | Why Not YOLO Only? |
| --- | --- | --- |
| Eye closure, blinking, yawning | **MediaPipe Face Mesh** (468+ landmarks) + EAR/MAR + optional **PyTorch Eye CNN** | YOLO predicts coarse bounding boxes, not sub-pixel eyelid/lip geometry required for EAR/MAR. |
| Head pose (pitch/yaw/roll) | **cv2.solvePnP** on canonical 3D facial points | Exact 3D rotation angles directly measure nodding, off-road gaze, and head droop. |
| Alcohol container detection | **YOLOv8n / YOLO11n** fine-tuned on custom alcohol classes | Ideal for real-time multi-object localization of bottles, cans, and glasses inside cabin clutter. |
| Potential cardiac distress cues | **MediaPipe Pose** + **frame-diff motion energy** + temporal droop/collapse rules | Requires posture trajectory & stillness tracking over time, not single-frame classification. |
| False-positive suppression | **Temporal hysteresis + EMA smoothing + cooldown windows** | Prevents single-frame blinks or transient glare from firing alarms. |

## 5. Privacy & Security Design

- **In-memory video processing**: Raw webcam frames are decoded, analyzed, and discarded immediately; `SAVE_INCIDENT_SNAPSHOTS` defaults to `false`.
- **Password security**: Argon2id hashing via `pwdlib`.
- **Authentication & RBAC**: Signed HS256 JWT with expiration; drivers only access their own sessions/incidents, admins manage fleet overview.
- **SQL injection defense**: Parameterized SQLAlchemy 2.0 ORM queries throughout.
- **Honest limitations**: Both alcohol and cardiac distress API payloads and UI views explicitly state what a camera can and cannot determine.
