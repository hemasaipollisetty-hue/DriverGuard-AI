# Final-Year Engineering Project Report

## Title
**Vision-Based Driver Monitoring and Alert System Using YOLO Deep Learning Models for Detecting Sleep Deprivation, Alcohol Intake, and Heart Attack Risks**

---

## Chapter 1: Introduction
Road traffic accidents caused by driver fatigue, impaired driving, and sudden medical emergencies remain a major global safety challenge. This project designs and implements an integrated, real-time, non-intrusive web-based monitoring platform that fuses specialized computer vision models with temporal risk scoring and multi-channel alerting.

### 1.1 Objectives
1. Detect drowsiness and sleep deprivation indicators (prolonged eye closure, PERCLOS, yawning, abnormal blink rate, head nodding).
2. Detect visible alcohol containers via YOLOv8/YOLO11 and fuse them with behavioral head-sway indicators — explicitly distinguishing *suspected risk* from confirmed intoxication.
3. Monitor visual posture anomalies (severe prolonged head droop, sudden collapse, extended low-motion unresponsiveness) as potential medical distress cues — explicitly noting that a camera cannot diagnose a heart attack.
4. Provide an authenticated full-stack dashboard with live video overlays, audio/visual alerts, emergency contact notifications, incident history, analytics, and admin controls.

---

## Chapter 2: Literature Survey & Model Rationale
Rather than forcing every detection task into a single object detector, modern Driver Monitoring Systems (DMS) adopt a **multi-model specialist pipeline**:
- **Eye/Mouth Geometry**: MediaPipe Face Mesh (468+ 3D landmarks) enables lightweight computation of Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR), plus `cv2.solvePnP` 3D head pose estimation.
- **Object Localization**: Ultralytics YOLOv8/YOLO11 offers strong accuracy-to-latency trade-offs for cabin object detection (bottles, cans, glasses).
- **Posture & Motion**: Frame-difference motion energy and MediaPipe Pose track collapse trajectories and stillness durations over time.
- **Temporal Filtering**: EMA smoothing, consecutive-duration hysteresis, and cooldown windows substantially lower false-positive alert rates compared to single-frame classifiers.

---

## Chapter 3: System Architecture & Methodology
See [architecture.md](architecture.md) and [uml_diagrams.md](uml_diagrams.md) for full architecture diagrams, workflow, database ER schema, and UML specifications.

### Key Mathematical Formulations
- **Eye Aspect Ratio (EAR)**:
  $$EAR = \frac{\lVert p_2 - p_6 \rVert + \lVert p_3 - p_5 \rVert}{2 \lVert p_1 - p_4 \rVert}$$
- **Mouth Aspect Ratio (MAR)**:
  $$MAR = \frac{\lVert t_1 - b_1 \rVert + \lVert t_2 - b_2 \rVert + \lVert t_3 - b_3 \rVert}{3 \lVert l - r \rVert}$$
- **Composite Risk Fusion**:
  $$R_{raw} = \min\big(100, \max(0.40 S_d + 0.25 S_a + 0.35 S_c,\; 0.90 \max(S_d, S_a, S_c))\big)$$
  $$R_t = \alpha R_{raw} + (1 - \alpha) R_{t-1}, \quad \alpha = 0.35$$

---

## Chapter 4: Implementation Details
- **Backend**: Python FastAPI, WebSockets, SQLAlchemy 2.0 (SQLite / PostgreSQL / MySQL), Argon2id password hashing, HS256 JWT, OpenCV, MediaPipe Face Mesh/Pose (with honest OpenCV Haar fallback), Ultralytics YOLOv8/YOLO11 (with honest weights-status reporting), SMTP/Webhook alert dispatcher.
- **Frontend**: React 18, Vite, Tailwind CSS, Chart.js, Lucide icons, Web Audio API alarm synthesis, live HTML5 Canvas bounding-box & landmark overlay.
- **ML Pipeline**: Modular scripts under `ml/training/` and `ml/evaluation/` plus a Google Colab notebook for GPU training and YOLOv8 vs YOLO11 benchmarking.

---

## Chapter 5: Testing, Evaluation & Lighting Robustness
- Automated unit and API integration tests live under `tests/` covering EAR/MAR math, blink/PERCLOS hysteresis, container filtering, missing-weight honesty, posture-drop/unresponsiveness triggers, risk-engine cooldowns, authentication, RBAC, and incident persistence.
- Quantitative dataset metrics and YOLOv8 vs YOLO11 comparisons should be recorded in [model_evaluation_report.md](model_evaluation_report.md) after running the training/evaluation scripts on the target public datasets.

---

## Chapter 6: Privacy, Ethics, and Limitations
1. **Non-diagnostic scope**: The system never claims to measure BAC or diagnose myocardial infarction.
2. **Privacy by design**: Raw frames are processed strictly in memory and discarded immediately unless snapshot saving is explicitly enabled.
3. **Environmental limits**: Sunglasses, heavy occlusion, extreme backlighting, or pitch-dark cabins without IR illumination degrade facial landmark accuracy.
4. **False-positive risk**: Yawning vs speaking, water bottles vs alcohol bottles, and bending down to pick up an object can produce false cues; multi-indicator temporal gating reduces (but cannot eliminate) these events.

---

## Chapter 7: Conclusion & Future Scope
This project delivers an extensible, research-ready DMS foundation. Future work includes IR night-vision camera testing, ONNX/TensorRT edge deployment on Jetson Nano / Raspberry Pi 5, federated on-device model personalization, and multi-sensor fusion (heart-rate wearable / steering-wheel torque / breathalyzer hardware).
