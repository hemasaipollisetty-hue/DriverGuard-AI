# DriverGuard AI — Vision-Based Driver Monitoring and Alert System Using YOLO Deep Learning Models for Detecting Sleep Deprivation, Alcohol Intake, and Heart Attack Risks

A full-stack, research-oriented Driver Monitoring System (DMS) combining **MediaPipe Face Mesh (EAR, MAR, head pose, PERCLOS)**, **YOLO11/YOLOv8 container detection + head-pose sway analysis**, and **posture/unresponsiveness distress monitoring** with a **FastAPI + WebSocket backend**, **SQLAlchemy ORM database**, and **React + Tailwind + Chart.js dashboard**.

> **Important Safety & Honesty Disclaimers**
> - **Alcohol-Risk Monitoring:** Visual indicators suggest *possible impairment risk only*. A camera cannot measure Blood Alcohol Concentration (BAC) or confirm alcohol consumption.
> - **Medical / Cardiac Distress Monitoring:** A camera *cannot diagnose a heart attack or cardiac condition*. Alerts flag prolonged severe head drooping, downward posture drop, or extended unresponsiveness requiring prompt medical assessment.
> - **No Fabricated Results:** When optional packages or custom weights (`mediapipe`, `ultralytics`, `alcohol_yolo11n.pt`) are unavailable, the backend reports its active fallback engine (`opencv_fallback`, `active_coco`, or `behavioral_only`) and does not fabricate detections or benchmark metrics.

## Features
- **Drowsiness / Sleep-Deprivation Monitoring:** MediaPipe Face Mesh (`EAR`, `MAR`, 3D head pose via `cv2.solvePnP`, blink rate, PERCLOS) with automatic OpenCV Haar Cascade fallback.
- **Alcohol-Related Visual Risk Analysis:** Ultralytics YOLO container detection (`active_custom` with `alcohol_yolo11n.pt`, or `active_coco` fallback with `yolo11n.pt` for generic `bottle`, `wine glass`, and `cup`) combined with rolling head-yaw/roll sway variance.
- **Posture & Unresponsiveness Distress Monitoring:** MediaPipe Pose nose-to-shoulder check, rolling baseline posture drop detection, frame-difference motion energy, and face-loss-after-drop tracking.
- **Risk Fusion & Alerting:** Exponential moving average (EMA) risk scoring with dominant-peak protection, per-category cooldowns, UI alert banner, Web Audio alert, and optional SMTP/webhook escalation (`dry_run` when unconfigured).
- **Dashboard & API:** JWT-authenticated (`HS256`, Argon2id password hashing) React dashboard with Live Monitor (browser webcam over WebSocket), Incident History (filtering & CSV export), Driver Profile, and Admin summary views.

## Technologies Used
- **Backend:** Python 3.11, FastAPI, Uvicorn, WebSockets, SQLAlchemy (SQLite default; PostgreSQL/MySQL compatible), Pydantic, `pwdlib[argon2]`, `httpx`
- **Computer Vision & ML:** MediaPipe (`0.10.21`), Ultralytics YOLO (`>=8.3.0`), PyTorch + TorchVision (CPU or CUDA), OpenCV, NumPy (`1.26.4`), SciPy, scikit-learn, Pandas, Matplotlib, Pillow
- **Frontend:** React 18, Vite 6, React Router 6, Tailwind CSS 3, Chart.js (`react-chartjs-2`), Lucide Icons

## Project Architecture
```text
driver-monitoring-system/
├── backend/
│   ├── requirements.txt
│   └── app/
│       ├── main.py            # FastAPI entrypoint & DB initialization/seeding
│       ├── config.py          # Environment config & detection thresholds
│       ├── security.py        # Argon2id hashing & HS256 JWT helpers
│       ├── alerts.py          # Multi-channel alert dispatcher & audit logs
│       ├── risk_engine.py     # EMA fusion, dominant-peak protection, cooldowns
│       ├── pipeline.py        # Per-session real-time frame pipeline
│       ├── api/               # auth, drivers, incidents, monitor (REST + WS)
│       ├── db/                # SQLAlchemy connection, ORM models, idempotent seed
│       └── detectors/         # drowsiness.py, alcohol.py, distress.py, types.py
├── frontend/
│   ├── package.json
│   ├── vite.config.js         # Proxies /api (HTTP + WS) to 127.0.0.1:8000
│   └── src/
│       ├── main.jsx / App.jsx
│       ├── components/        # Navbar, VideoFeed, AlertBanner, RiskGauge, Charts
│       ├── pages/             # Login, Monitor, History, Admin
│       └── services/          # api.js, monitorSocket.js
├── ml/
│   ├── datasets/              # Public dataset guide & alcohol_data.yaml template
│   ├── training/              # train_yolo_alcohol.py, train_drowsiness_cnn.py
│   ├── evaluation/            # compare_yolo_versions.py, evaluate_models.py
│   ├── notebooks/             # driver_monitoring_experiments.ipynb
│   └── weights/               # Place .pt / .pth model weights here (ignored by Git)
├── tests/                     # Unit & FastAPI integration tests (unittest)
├── docs/                      # Architecture, UML diagrams, report, paper draft
└── .env.example
```

## Installation (Windows 11 / Python 3.11)

> **Important Python 3.11 Compatibility Note:** The existing detector code uses MediaPipe's legacy `mp.solutions` API (`FaceMesh` and `Pose`), which was removed in MediaPipe `0.10.30+`. Pin `mediapipe==0.10.21`, `numpy==1.26.4`, and `opencv-python==4.10.0.84` so dependencies stay compatible. *(On Python 3.13 without MediaPipe, the backend falls back to `opencv_fallback`.)*

### 1. Create a Python 3.11 Virtual Environment
*(If your project is inside OneDrive, create the venv outside OneDrive to avoid sync locks.)*
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install Backend Dependencies
Install CPU-only PyTorch (or choose a CUDA wheel from pytorch.org if using an NVIDIA GPU), then install the pinned vision stack and remaining requirements:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "numpy==1.26.4" "opencv-python==4.10.0.84" "mediapipe==0.10.21" "ultralytics>=8.3.0"
pip install -r backend/requirements.txt
```
*(If `mediapipe` installs `opencv-contrib-python`, verify compatibility with `pip check`.)*

### 3. Configure Environment
```powershell
Copy-Item .env.example .env
```
`JWT_SECRET_KEY` is **required** — the backend refuses to start if it is missing or empty. Generate a strong secret and place it in `.env`:
```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```
Update database URL and optional SMTP/webhook settings in `.env` as needed. Never commit `.env` or `driver_monitoring.db*`.

### 4. Optional YOLO Fallback Weights
With internet access, download COCO pretrained `yolo11n.pt` into `ml/weights/yolo11n.pt`:
```powershell
python -c "from ultralytics import YOLO; YOLO('ml/weights/yolo11n.pt')"
```
For custom alcohol-class detection, place a trained `alcohol_yolo11n.pt` into `ml/weights/`.

### 5. Install Frontend Dependencies
```powershell
cd frontend
npm install
```

## Running the Application

**Terminal 1 — Backend (`http://127.0.0.1:8000`):**
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Interactive API docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Frontend (`http://localhost:5173`):**
```powershell
cd frontend
npm run dev
```

## Local Evaluation Accounts
Automatic account seeding is **disabled by default** (`SEED_DEMO_USERS=false`). You can either:
1. Register a new account directly from the **Register Driver** tab on the login page, or
2. Opt in to local seeding by setting these variables in your local `.env` before starting the backend:
   ```env
   SEED_DEMO_USERS=true
   DEFAULT_ADMIN_EMAIL=your-local-admin@example.com
   DEFAULT_ADMIN_PASSWORD=<strong-local-password>
   DEFAULT_DRIVER_EMAIL=your-local-driver@example.com
   DEFAULT_DRIVER_PASSWORD=<strong-local-password>
   ```
**Never use placeholder or shared credentials outside local development.**

## Testing & Build Verification
```powershell
# Run unit tests (detector & risk-engine modules)
python -m unittest tests.test_alcohol tests.test_distress tests.test_drowsiness tests.test_risk_engine -v

# Run API integration test in its own process (uses a temporary SQLite DB)
python -m unittest tests.test_api -v

# Verify frontend production build
cd frontend
npm run build
```

## Known Limitations
- **Missing custom weights & datasets:** `ml/weights/alcohol_yolo11n.pt`, `ml/weights/drowsiness_eye_cnn.pth`, and training datasets are not included in this repository. Without `alcohol_yolo11n.pt`, YOLO runs in generic COCO fallback mode (`bottle`, `wine glass`, `cup` only).
- **CNN checkpoint unused:** `ml/training/train_drowsiness_cnn.py` trains an eye-state CNN, but `backend/app/detectors/drowsiness.py` does not currently load `drowsiness_eye_cnn.pth`.
- **No pre-populated accuracy benchmarks:** Model evaluation accuracy tables in `docs/model_evaluation_report.md` are marked `[TBD]` until run on downloaded datasets.
- **Test discovery import order:** Running `python -m unittest discover -s tests` imports `test_alcohol.py` before `test_api.py`, which loads `backend.app.config.settings` before `test_api.py` overrides `DATABASE_URL` and `ENABLE_MEDIAPIPE=false`. Run `tests.test_api` in its own command to keep it isolated on a temporary DB.
- **Notifications:** Email SMTP and HTTP webhook escalation operate in `dry_run_unconfigured` mode until credentials are set in `.env`.
- **Licensing note:** Verify upstream license obligations before redistribution or commercial use (for example, Ultralytics YOLO is distributed under AGPL-3.0).

## Documentation
- [System Architecture & DB Schema](docs/architecture.md)
- [UML & ER Diagrams](docs/uml_diagrams.md)
- [Final-Year Project Report](docs/project_report.md)
- [Research Paper Draft](docs/research_paper.md)
- [Model Evaluation Report](docs/model_evaluation_report.md)
