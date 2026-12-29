# Research Paper Draft (IEEE Format)

**Title:** *A Multi-Model Vision-Based Driver Monitoring System Combining Facial Geometry, YOLO Container Detection, and Temporal Distress Analysis*

## Abstract
Driver fatigue, alcohol-related impairment, and sudden in-cabin medical emergencies contribute significantly to road fatalities. Existing single-model camera systems frequently suffer from high false-positive rates or conflate fundamentally different visual tasks. This paper presents a modular, real-time, web-based Driver Monitoring System (DMS) that assigns each safety task to a specialized computer vision component: MediaPipe Face Mesh with Eye/Mouth Aspect Ratios and `solvePnP` 3D head pose for drowsiness; YOLOv8/YOLO11 object detection fused with rolling head-pose sway variance for suspected alcohol-related risk; and temporal posture-drop and frame-difference motion energy analysis for potential medical distress. Outputs are combined via an explainable Exponential Moving Average (EMA) risk engine with dominant-peak protection and cooldown gating. We emphasize responsible AI transparency by distinguishing suspected impairment from confirmed intoxication and explicitly documenting that vision alone cannot diagnose cardiac events.

**Keywords—** Driver Monitoring System, YOLOv8, YOLO11, MediaPipe Face Mesh, Eye Aspect Ratio, PERCLOS, Temporal Risk Fusion, Explainable AI.

## I. Introduction
Conventional DMS deployments often target a single hazard (typically eye closure) or rely solely on object detectors incapable of sub-pixel facial landmark analysis. Our system contributes:
1. A decoupled multi-model architecture exposed via a real-time FastAPI WebSocket pipeline.
2. Multi-indicator fusion requiring temporal persistence before emitting high-severity alerts.
3. Honest runtime degradation and explicit disclaimer propagation from API to UI.
4. A reproducible training and benchmarking harness comparing YOLOv8 and YOLO11 variants.

## II. Methodology
### A. Drowsiness & Sleep Deprivation Module
Six-point EAR and eight-point MAR are computed per frame from MediaPipe Face Mesh landmarks, complemented by 60-second rolling blink rate and PERCLOS. A 6-point canonical 3D head model solved via `cv2.solvePnP` yields pitch, yaw, and roll angles for nod and off-road gaze detection.

### B. Alcohol-Related Impairment Risk Module
YOLOv8n/YOLO11n detects visible containers in the cabin. To avoid conflating water bottles with impairment, alerts require sustained container presence combined with behavioral cues (elevated head-yaw/roll standard deviation and co-occurring fatigue).

### C. Potential Medical Distress Module
Vertical face/pose centroid collapse velocity, prolonged severe head droop, extended low frame-difference motion energy, and post-drop face disappearance are fused into a distress risk score.

### D. Temporal Risk Engine
An EMA smoother ($\alpha=0.35$) dampens transient noise while a dominant-peak term ($0.90 \max(S_i)$) preserves urgent distress alerts. Category-specific cooldown timers prevent alarm fatigue.

## III. Experimental Setup & Evaluation Protocol
- **Drowsiness Datasets:** MRL Eye, YawDD, UTA-RLDD, NTHU-DDD (subject-independent splits).
- **Alcohol Container Datasets:** Open Images v7 / licensed Roboflow alcohol subsets (YOLO format).
- **Metrics:** Precision, Recall, Macro F1-score, Confusion Matrix, mAP@50, mAP@50–95, p95 latency (ms), and FPS.
- **Results:** *[Populate exact measured values from `ml/evaluation/outputs/` after running training on GPU; do not insert synthetic figures.]*

## IV. Ethical Considerations & Limitations
- Privacy is preserved through in-memory processing without storing raw video.
- Non-diagnostic framing prevents unsafe over-reliance on camera alerts for BAC or cardiac diagnosis.
- Domain shift across lighting, eyewear, demographics, and camera mounting angles must be tested rigorously prior to any real-vehicle pilot.

## V. Conclusion
By combining specialized visual detectors with temporal risk fusion, honest fallback reporting, and explainable incident auditing, the proposed platform provides a robust, reproducible framework for academic evaluation and real-time driver safety research.
